"""Pure-RL Aerial 360° High-Spinning Toss Teacher (Warm-Started from Mini-Aerial Skill 3, Zero Demos).

Starts at Step 0 already tossing & catching ~10-15 times / 10s at z≈19-20cm, and uses
super-linear Deferred Catch Settlement (Peak Height × Mid-Air Spin Degrees) + active spin-up
energy to push tosses dramatically higher (25-40cm) and spinning 180°-360° in mid-air!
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
    NUM_SKILLS,
    OBS_DIM,
    RL_DT,
    EmpiricalNorm,
    FreestyleActor,
    GPUReplayBuffer,
    TwinDistributionalCritic,
    shaft_np,
    shaft_torch,
)


class WarpAerial360Env:
    def __init__(self, scene_path: str, num_envs: int = 1024, max_steps: int = 250):
        self.n = num_envs
        self.max_steps = max_steps  # 10.0s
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
        self.cw_cum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.cw_max = torch.zeros(num_envs, dtype=torch.float32, device=self.device)

        self.has_caught_once = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.air_steps_cur = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.pending_air_bonus = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.toss_peak_z = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.toss_air_spin = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.catches_ep = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.best_air_spin_ep = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.best_peak_z_ep = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.ep_return = torch.zeros(num_envs, dtype=torch.float32, device=self.device)

        self.cmd_s3 = torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device).unsqueeze(0).expand(num_envs, -1)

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
        # 30% of drops start spinning so catching high-spinning throws is rock-solid
        spin_drop = is_off & (torch.rand(k, device=dev) < 0.30)
        if spin_drop.any():
            n_sd = int(spin_drop.sum())
            self.q[idx[spin_drop], 24] = 0.25 + 0.20 * torch.rand(n_sd, device=dev)
            self.v[idx[spin_drop], 27] = -(8.0 + 10.0 * torch.rand(n_sd, device=dev))

        self.warm[idx] = 0.0
        self.ctrl[idx] = 0.0
        self.ctrl[idx, ::2] = self.q_base.unsqueeze(0)
        self.overflow[idx] = 0
        self.flags[idx] = 0
        self.step_count[idx] = 0
        self.q_target[idx] = self.q_base.unsqueeze(0)
        self.prev_action[idx] = 0.0
        self.cw_cum[idx] = 0.0
        self.cw_max[idx] = 0.0
        self.has_caught_once[idx] = ~is_off
        self.air_steps_cur[idx] = 0.0
        self.pending_air_bonus[idx] = 0.0
        self.toss_peak_z[idx] = 0.0
        self.toss_air_spin[idx] = 0.0
        self.catches_ep[idx] = 0.0
        self.best_air_spin_ep[idx] = 0.0
        self.best_peak_z_ep[idx] = 0.0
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
        tips = self.xpos[:, self.tip_idx, :]
        tip_dists = torch.linalg.norm(tips - pen_pos.unsqueeze(1), dim=-1) * 4.0
        spin_ind = torch.stack((-self.v[:, 27] * 0.2, torch.linalg.norm(self.v[:, 22:24], dim=-1)), dim=-1)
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
                self.cmd_s3,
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
        self.cw_cum += dtheta_cw
        new_max = torch.maximum(self.cw_max, self.cw_cum)
        delta_hwm = new_max - self.cw_max
        self.cw_max.copy_(new_max)

        pen_pos = self.q[:, 22:25]
        ax = shaft_torch(self.q)
        abs_az = ax[:, 2].abs()
        xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
        tips = self.xpos[:, self.tip_idx, :]
        min_tip_dist = torch.linalg.norm(tips - pen_pos.unsqueeze(1), dim=-1).min(dim=-1).values
        near_hand = (min_tip_dist < 0.085) & (pen_pos[:, 2] > 0.08) & (pen_pos[:, 2] < 0.23)
        horiz_score = torch.exp(-3.5 * abs_az)
        pos_score = torch.exp(-10.0 * xy_dist)
        omega_cw = dtheta_cw / RL_DT

        self.has_caught_once |= (min_tip_dist < 0.045) & (pen_pos[:, 2] < 0.162)

        in_air = (
            self.has_caught_once
            & (min_tip_dist > 0.045)
            & (pen_pos[:, 2] > 0.155)
            & (pen_pos[:, 2] < 0.65)
            & (xy_dist < 0.13)
        )
        self.air_steps_cur = torch.where(in_air, self.air_steps_cur + 1.0, self.air_steps_cur)
        self.toss_peak_z = torch.where(in_air, torch.maximum(self.toss_peak_z, pen_pos[:, 2]), self.toss_peak_z)
        self.toss_air_spin = torch.where(in_air, self.toss_air_spin + dtheta_cw, self.toss_air_spin)
        self.pending_air_bonus = torch.where(
            in_air,
            (self.pending_air_bonus + 4.0 * horiz_score).clamp_max(32.0),
            self.pending_air_bonus,
        )

        # Smooth flight reward (height + mid-air angular speed, capped at 16 steps) + Deferred Height×Spin Catch Payout!
        h_live = torch.clamp(pen_pos[:, 2] - 0.155, 0.0, 0.30)
        air_step_rew = torch.where(
            in_air & (self.air_steps_cur <= 16.0),
            horiz_score * (2.2 + 18.0 * h_live + 1.2 * torch.clamp(omega_cw.abs() / 5.0, 0.0, 2.5)),
            torch.zeros_like(horiz_score),
        )

        caught_after_air = (
            self.has_caught_once
            & (min_tip_dist < 0.042)
            & (pen_pos[:, 2] > 0.085)
            & (pen_pos[:, 2] < 0.152)
            & (self.air_steps_cur >= 2.0)
        )
        h_gain = torch.clamp(self.toss_peak_z - 0.155, 0.0, 0.35)  # meters above 15.5cm
        spin_turns = torch.clamp(self.toss_air_spin.abs() / (2.0 * np.pi), 0.0, 1.5)
        # Smooth, low-variance deferred catch bonus scaling super-linearly with Height × Mid-Air Spin!
        catch_payout = torch.where(
            caught_after_air,
            18.0 + 320.0 * h_gain + 140.0 * spin_turns + 650.0 * h_gain * spin_turns,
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
        self.pending_air_bonus = torch.where(caught_after_air, torch.zeros_like(self.pending_air_bonus), self.pending_air_bonus)
        self.toss_peak_z = torch.where(caught_after_air, torch.zeros_like(self.toss_peak_z), self.toss_peak_z)
        self.toss_air_spin = torch.where(caught_after_air, torch.zeros_like(self.toss_air_spin), self.toss_air_spin)

        act_rate = (a - self.prev_action).square().mean(dim=-1)
        qvel_pen = self.v[:, :22].square().mean(dim=-1).clamp_max(50.0)
        xy_vel = torch.linalg.norm(self.v[:, 22:24], dim=-1)
        self.prev_action.copy_(a)

        # Keep active spin energy (9.0x HWM) so the pen builds fast angular velocity before launching high!
        r_main = (
            0.08 * horiz_score * pos_score
            + air_step_rew
            + catch_payout
            + torch.where(near_hand, 9.0 * torch.clamp(delta_hwm, 0.0, 0.45) * horiz_score, torch.zeros_like(delta_hwm))
            - 0.02 * xy_vel
            - 0.004 * act_rate
            - 0.0003 * qvel_pen
        )
        reward = torch.clamp(r_main, min=0.0)

        bad_num = (~torch.isfinite(self.q).all(dim=-1)) | (~torch.isfinite(self.v).all(dim=-1))
        overflowed = self.flags != 0
        dropped = floor_hit | (xy_dist > 0.185) | ((pen_pos[:, 2] < 0.22) & (abs_az > 0.85))
        terminated = dropped | overflowed | bad_num
        truncated = self.step_count >= self.max_steps

        reward = torch.where(terminated, torch.zeros_like(reward), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=350.0, neginf=0.0)
        self.ep_return += reward

        done_any = terminated | truncated
        completed_stats = None
        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            completed_stats = (
                self.ep_return[d_idx].detach().cpu().numpy(),
                self.catches_ep[d_idx].detach().cpu().numpy(),
                self.best_peak_z_ep[d_idx].detach().cpu().numpy(),
                self.best_air_spin_ep[d_idx].detach().cpu().numpy(),
                (self.step_count[d_idx].float() * RL_DT).detach().cpu().numpy(),
            )

        next_obs_buf = self._get_obs()
        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            self._write_reset_states(d_idx)
            with torch.cuda.stream(self.s_torch), wp.ScopedStream(self.s_wp):
                mjw.kinematics(self.model, self.data)
            self.s_torch.synchronize()
        return self._get_obs(), next_obs_buf, reward, terminated.float(), completed_stats


@torch.no_grad()
def evaluate_aerial360_cpu(actor: FreestyleActor, obs_norm: EmpiricalNorm, scene_path: str, device, seeds=range(845230, 845246)):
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
    cmd_s3 = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)

    catches_l, pz_l, spin_l, ms_l, surv_l, full_l = [], [], [], [], [], []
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
        caught_once = False
        air_steps = 0
        air_pending = 0.0
        toss_pz = 0.0
        toss_spin = 0.0
        catches = 0
        ep_pzs, ep_spins, ep_ms = [], [], []

        for step_i in range(250):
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
                    cmd_s3,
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

            pen_p = d.qpos[22:25]
            min_td = float(np.min([np.linalg.norm(d.xpos[b] - pen_p) for b in FINGERTIP_BODIES]))
            if min_td < 0.045 and pen_p[2] < 0.162:
                caught_once = True
            if caught_once and min_td > 0.045 and pen_p[2] > 0.155:
                air_steps += 1
                air_pending = min(32.0, air_pending + 4.0)
                toss_pz = max(toss_pz, float(pen_p[2]))
                toss_spin += -dtheta_step
            elif caught_once and min_td < 0.042 and pen_p[2] < 0.152 and air_steps >= 2:
                catches += 1
                ep_pzs.append(toss_pz * 100.0)
                ep_spins.append(abs(toss_spin) * 180.0 / np.pi)
                ep_ms.append(air_steps * RL_DT * 1000.0)
                air_steps = 0
                air_pending = 0.0
                toss_pz = 0.0
                toss_spin = 0.0

        catches_l.append(float(catches))
        if ep_pzs:
            pz_l.append(float(np.max(ep_pzs)))
            spin_l.append(float(np.max(ep_spins)))
            ms_l.append(float(np.max(ep_ms)))
        surv_l.append(steps_done * RL_DT)
        full_l.append(0.0 if dropped else 1.0)

    actor.train()
    return {
        "catches_mean": float(np.mean(catches_l)),
        "peak_z_cm": float(np.mean(pz_l)) if pz_l else 0.0,
        "peak_z_max_cm": float(np.max(pz_l)) if pz_l else 0.0,
        "air_spin_deg": float(np.mean(spin_l)) if spin_l else 0.0,
        "air_spin_max_deg": float(np.max(spin_l)) if spin_l else 0.0,
        "air_ms": float(np.mean(ms_l)) if ms_l else 0.0,
        "surv_s": float(np.mean(surv_l)),
        "full_rate": float(np.mean(full_l)),
    }


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = WarpAerial360Env(scene_path=args.scene, num_envs=args.num_envs, max_steps=args.max_steps)
    obs_norm = EmpiricalNorm(BASE_OBS_DIM).to(device)
    actor = FreestyleActor(OBS_DIM, ACT_DIM).to(device)

    ck = torch.load(args.resume, map_location=device, weights_only=False)
    actor.load_state_dict(ck["actor"])
    obs_norm.load_state_dict(ck["obs_norm"])
    init_actor = copy.deepcopy(actor)
    init_actor.eval()
    for p_i in init_actor.parameters():
        p_i.requires_grad_(False)
    print(f"[AERIAL360] Warm-started exact 93-dim Aerial Skill 3 from {args.resume} (with trust-region anchor!)", flush=True)

    # Calibrated C51 (v_max=550, q_init=120) so Critic settles fast without overestimation shock!
    critic = TwinDistributionalCritic(OBS_DIM, ACT_DIM, num_atoms=101, v_min=-10.0, v_max=550.0).to(device)
    with torch.no_grad():
        for qn in (critic.q1, critic.q2):
            qn.net[-1].bias.copy_(-0.0008 * (qn.support - 120.0).square())
    target_actor = copy.deepcopy(actor)
    target_critic = copy.deepcopy(critic)

    # Gentler actor LR (7e-5 vs critic 3e-4) prevents destroying the warm-started throwing manifold!
    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    rb = GPUReplayBuffer(args.num_envs, args.buffer_len, OBS_DIM, ACT_DIM, device)

    log_sigmas = torch.linspace(np.log(0.04), np.log(0.24), args.num_envs, device=device)
    env_sigmas = torch.exp(log_sigmas).unsqueeze(1)

    obs = env.reset_all()
    obs_norm.update(obs)

    total_iters = args.total_steps // args.num_envs
    warmup_iters = max(25, args.warmup_steps // args.num_envs)
    t0 = time.time()
    history = []
    best_score = -1e9
    r_ret, r_cat, r_pz, r_sp, r_surv = [], [], [], [], []
    q_loss_val = q_mean_val = 0.0

    for it in range(1, total_iters + 1):
        global_step = it * args.num_envs
        with torch.no_grad():
            nobs = obs_norm(obs)
            mu = actor(nobs)
            actions = torch.clamp(mu + torch.randn_like(mu) * env_sigmas, -1.0, 1.0)

        next_obs_after, next_obs_buf, rew, term, stats = env.step(actions)
        obs_norm.update(next_obs_buf)
        rb.add(obs, actions, rew, next_obs_buf, term)
        obs = next_obs_after

        if stats is not None:
            r_ret.extend(stats[0].tolist())
            r_cat.extend(stats[1].tolist())
            r_pz.extend(stats[2].tolist())
            r_sp.extend(stats[3].tolist())
            r_surv.extend(stats[4].tolist())
            if len(r_ret) > 1000:
                r_ret, r_cat, r_pz, r_sp, r_surv = r_ret[-1000:], r_cat[-1000:], r_pz[-1000:], r_sp[-1000:], r_surv[-1000:]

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
                    # Smooth trust-region anchor to init_actor decays 250 -> 0 over first 1.5M steps (prevents collapse!)
                    anchor_frac = max(0.0, 1.0 - (it - args.actor_warmup_iters) / 1400.0)
                    anchor_w = 250.0 * anchor_frac
                    if anchor_w > 0.0:
                        with torch.no_grad():
                            init_act = init_actor(nb_obs)
                        a_loss = -0.5 * (q1_pi + q2_pi).mean() + anchor_w * F.mse_loss(pi_act, init_act)
                    else:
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
            rec = {
                "iter": it,
                "steps": global_step,
                "ticks_50hz": global_step * ACTION_REPEAT,
                "elapsed_s": round(elapsed, 1),
                "train_ret": float(np.mean(r_ret)) if r_ret else float("nan"),
                "train_catches": float(np.mean(r_cat)) if r_cat else float("nan"),
                "train_peak_z": float(np.mean(r_pz)) if r_pz else float("nan"),
                "train_air_spin": float(np.mean(r_sp)) if r_sp else float("nan"),
                "train_surv": float(np.mean(r_surv)) if r_surv else float("nan"),
                "q_mean": round(q_mean_val, 2),
                "q_loss": round(q_loss_val, 3),
            }
            if it == warmup_iters or it % args.eval_every == 0 or it == total_iters:
                ev = evaluate_aerial360_cpu(actor, obs_norm, args.scene, device)
                rec["eval_cpu"] = ev
                score = (
                    min(ev["catches_mean"], 10.0) * 0.6
                    + (ev["air_spin_deg"] / 30.0)
                    + max(0.0, ev["peak_z_cm"] - 16.0) * 0.55
                    + 4.0 * ev["full_rate"]
                )
                rec["score"] = round(score, 3)
                if score > best_score:
                    best_score = score
                    torch.save(
                        {
                            "actor": actor.state_dict(),
                            "obs_norm": obs_norm.state_dict(),
                            "step": global_step,
                            "skill": "aerial360",
                            "eval_cpu": ev,
                        },
                        ckpt_dir / "specialist_aerial360_best.pt",
                    )
                print(
                    f"[AERIAL360] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps) | "
                    f"tr: catch={rec['train_catches']:4.1f} z={rec['train_peak_z']:4.1f}cm spin={rec['train_air_spin']:5.1f}° surv={rec['train_surv']:4.1f}s | "
                    f"CPU(10s): catch={ev['catches_mean']:4.1f} z={ev['peak_z_cm']:4.1f}cm(max={ev['peak_z_max_cm']:4.1f}) "
                    f"airSpin={ev['air_spin_deg']:5.1f}°(max={ev['air_spin_max_deg']:5.1f}°) hang={ev['air_ms']:3.0f}ms "
                    f"full={ev['full_rate']*100:3.0f}% score={score:5.2f} | Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[AERIAL360] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps) | "
                    f"tr: ret={rec['train_ret']:6.1f} catch={rec['train_catches']:4.1f} z={rec['train_peak_z']:4.1f}cm "
                    f"spin={rec['train_air_spin']:5.1f}° surv={rec['train_surv']:4.1f}s | Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                    flush=True,
                )
            history.append(rec)
            (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"actor": actor.state_dict(), "obs_norm": obs_norm.state_dict(), "step": total_iters * args.num_envs, "skill": "aerial360"},
        ckpt_dir / "specialist_aerial360_final.pt",
    )
    print(f"[AERIAL360] DONE in {time.time()-t0:.1f}s! Best score={best_score:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=str, default="assets/scene.npz")
    p.add_argument("--out-dir", type=str, default="runs/aerial360")
    p.add_argument("--resume", type=str, required=True)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--total-steps", type=int, default=3_500_000)
    p.add_argument("--warmup-steps", type=int, default=32_768)
    p.add_argument("--actor-warmup-iters", type=int, default=120)
    p.add_argument("--buffer-len", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--updates-per-iter", type=int, default=4)
    p.add_argument("--policy-freq", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--actor-lr", type=float, default=7e-5)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--tau", type=float, default=0.02)
    p.add_argument("--log-every", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())


if __name__ == "__main__":
    main()
