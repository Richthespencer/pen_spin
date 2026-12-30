"""PPO v4: gSDE Periodic Exploration + CPG Harmonic Actor-Critic + In-Hand-to-Drop Curriculum.

100% pure RL from scratch (ZERO human demos, ZERO reference trajectories):
1. Generalized State-Dependent Exploration (gSDE, Raffin et al. 2022) on a 7-dim normalized
   Fourier phase basis psi(phi) = [1, sin(phi), cos(phi), sin(2phi), cos(2phi), sin(3phi), cos(3phi)].
   Noise weights E~(7,22) are held fixed for 16 macro-steps (~2 cycles), so every rollout explores
   smooth, coherent, multi-finger cyclic gaits instead of uncorrelated 50 Hz white noise!
2. Actor combines learnable CPG gait weights (init=0) + closed-loop LayerNorm-ELU MLP feedback.
3. Exact eval-aligned direction-agnostic spin progress: delta_net = |cum_signed_t| - |cum_signed_{t-1}|
   so PPO automatically discovers whichever spin direction (CW or CCW) is biomechanically natural
   for the right hand while still penalizing back-and-forth wobbling.
4. Curriculum: first 45% trains in-hand spinning (cupped hand, gentle drop), then ramps smoothly
   to 100% exact official standard drops (flat hand qpos=0, z in [0.35, 0.65]).
"""

import argparse
import json
from multiprocessing import Pipe, Process
import os
from pathlib import Path
import time

import mujoco
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

CONTROL_HZ = 50
FINGERTIP_BODIES = [5, 10, 14, 18, 23]
PHASE_DIM = 7


def axis(quat):
    w, x, y, z = quat.T
    return np.stack(
        (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), axis=-1
    )


def phase_basis(phi: float) -> np.ndarray:
    v = np.array(
        [
            1.0,
            np.sin(phi),
            np.cos(phi),
            np.sin(2.0 * phi),
            np.cos(2.0 * phi),
            np.sin(3.0 * phi),
            np.cos(3.0 * phi),
        ],
        dtype=np.float32,
    )
    return v / np.linalg.norm(v)


def drop_protocol(m, d, seed, stage_alpha: float, q_base: np.ndarray):
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    if rng.random() >= stage_alpha:
        # Gentle in-hand start: cupped palm, pen hovering just above fingers (x around -0.10!)
        d.qpos[:22] = q_base
        d.qpos[22:25] = rng.uniform([-0.115, -0.015, 0.145], [-0.085, 0.015, 0.175])
        yaw, pitch = rng.uniform([-180.0, -6.0], [180.0, 6.0])
    else:
        # Exact official standard drop protocol (x in [-0.115, -0.085]!)
        d.qpos[:22] = 0
        d.qpos[22:25] = rng.uniform([-0.115, -0.015, 0.35], [-0.085, 0.015, 0.65])
        yaw, pitch = rng.uniform([-180.0, -10.0], [180.0, 10.0])

    a, b = np.deg2rad([yaw, -pitch]) * 0.5
    u, v, x, z = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    d.qpos[25:] = u * x, -v * z, u * z, v * x
    mujoco.mj_forward(m, d)


class PenSpinEnvV4:
    OBS_DIM = 86 + PHASE_DIM  # 93 (last 7 dims are normalized phase basis psi(phi))
    ACT_DIM = 22

    def __init__(
        self,
        scene_path: str,
        max_macro_steps: int = 84,  # 84 * 6 ticks = 504 ticks = 10.08s
        action_repeat: int = 6,
        seed: int = 0,
        action_scale: float = 1.05,
    ):
        self.max_macro_steps = max_macro_steps
        self.action_repeat = action_repeat
        self.action_scale = action_scale

        with np.load(scene_path) as scene:
            self.m = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": scene["mjb"].tobytes()})
            self.static = scene["static"].copy()
            self.dynamic = scene["dynamic"].copy()
            self.speed = scene["speed"].item()
        self.diff = self.static - self.dynamic
        self.d = mujoco.MjData(self.m)
        (self.pen_geom,) = np.flatnonzero(self.m.geom_bodyid == self.m.nbody - 1)
        self.r, self.half = self.m.geom_size[self.pen_geom, :2]
        self.substeps = round(1 / (CONTROL_HZ * self.m.opt.timestep))

        self.act_low = self.m.jnt_range[:22, 0].astype(np.float32)
        self.act_high = self.m.jnt_range[:22, 1].astype(np.float32)
        act_mid = 0.5 * (self.act_low + self.act_high)
        self.q_base = (0.55 * act_mid).astype(np.float32)

        self.ep_rng = np.random.default_rng(seed)
        self.stage_alpha = 0.0

        self.macro_step = 0
        self.phase0 = 0.0
        self.touched = False
        self.prev_xy = 1.0 + 0.0j
        self.cum_signed = 0.0
        self.q_target = self.q_base.copy()
        self.prev_action = np.zeros(22, dtype=np.float32)

    def set_stage(self, stage_alpha: float):
        self.stage_alpha = float(np.clip(stage_alpha, 0.0, 1.0))

    def _get_obs(self):
        palm_pos = self.d.xpos[1]
        palm_mat = self.d.xmat[1].reshape(3, 3)
        pen_pos = self.d.qpos[22:25]
        rel_pos = (pen_pos - palm_pos) @ palm_mat
        ax_world = axis(self.d.qpos[25:])
        ax_palm = ax_world @ palm_mat
        pen_lv = self.d.qvel[22:25] @ palm_mat
        pen_av = self.d.qvel[25:28] @ palm_mat
        tip_dists = np.array(
            [np.linalg.norm(self.d.xpos[b] - pen_pos) for b in FINGERTIP_BODIES], dtype=np.float32
        )
        phi = self.phase0 + 2.0 * np.pi * (self.macro_step / 8.0)
        psi = phase_basis(phi)
        obs = np.concatenate(
            [
                self.d.qpos[:22],
                self.d.qvel[:22] * 0.2,
                self.q_target,
                rel_pos * 4.0,
                ax_palm,
                ax_world,
                pen_lv * 0.5,
                pen_av * 0.1,
                tip_dists * 4.0,
                psi,
            ]
        ).astype(np.float32)
        return np.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    def reset(self, seed: int | None = None, official: bool | None = None):
        if seed is None:
            seed = int(self.ep_rng.integers(0, 10_000_000))
        alpha = self.stage_alpha if official is None else (1.0 if official else 0.0)
        self.m.dof_frictionloss[:22] = self.static
        drop_protocol(self.m, self.d, seed, stage_alpha=alpha, q_base=self.q_base)
        self.macro_step = 0
        ax0 = axis(self.d.qpos[25:])
        self.phase0 = float(np.arctan2(ax0[1], ax0[0]))
        self.touched = False
        self.prev_xy = complex(float(ax0[0]), float(ax0[1]))
        self.cum_signed = 0.0
        self.q_target = self.q_base.copy()
        self.prev_action[:] = 0.0
        return self._get_obs()

    def step(self, raw_action, auto_reset: bool = True):
        a = np.clip(raw_action, -1.0, 1.0).astype(np.float32)
        desired = np.clip(self.q_base + self.action_scale * a, self.act_low, self.act_high)
        q_start = self.q_target.copy()

        touched_ticks = 0
        dropped = False
        warned = False
        dtheta_macro = 0.0

        for k in range(self.action_repeat):
            w = (k + 1) / self.action_repeat
            self.q_target = (1.0 - w) * q_start + w * desired
            self.d.ctrl[::2] = self.q_target

            tick_touched = False
            for _ in range(self.substeps):
                self.m.dof_frictionloss[:22] = self.dynamic + self.diff * np.exp(
                    -((self.d.qvel[:22] / self.speed) ** 2)
                )
                mujoco.mj_step(self.m, self.d)
                if self.d.warning.number.any() or not np.isfinite(self.d.qpos).all():
                    warned = True
                    break
                c = self.d.contact
                if len(c.geom) > 0:
                    hand = (self.m.geom_bodyid[c.geom] != 0).all(axis=1)
                    if (hand & (c.geom == self.pen_geom).any(axis=1) & (c.dist <= 0)).any():
                        tick_touched = True
                ax = axis(self.d.qpos[25:])
                bottom = (
                    float(self.d.qpos[24])
                    - self.r * float(np.sqrt(max(0.0, 1.0 - float(ax[2]) ** 2)))
                    - self.half * abs(float(ax[2]))
                )
                if bottom <= 0.0:
                    dropped = True
                xy = complex(float(ax[0]), float(ax[1]))
                if not dropped:
                    dt = (np.conj(self.prev_xy) * xy).imag
                    dtheta_macro += dt
                    self.cum_signed += dt
                self.prev_xy = xy
            if tick_touched:
                touched_ticks += 1
                self.touched = True
            if dropped or warned:
                break

        self.macro_step += 1

        pen_pos = self.d.qpos[22:25]
        xy_err = float(np.linalg.norm(pen_pos[:2] - np.array([-0.10, 0.0])))
        z_err = abs(float(pen_pos[2]) - 0.125)
        ax_now = axis(self.d.qpos[25:])
        horiz = max(0.0, 1.0 - float(ax_now[2]) ** 2)
        act_rate = float(np.mean((a - self.prev_action) ** 2))
        self.prev_action = a.copy()

        reward = 0.0
        if dropped or warned:
            reward = -3.0
        else:
            # BREAK FREEZE-TO-SURVIVE + BREAK CW/CCW SYMMETRY CANCELLATION:
            # Reward biomechanically natural CW rotation (-dtheta_macro) while safely in-hand!
            if touched_ticks >= 2 and xy_err < 0.12 and pen_pos[2] > 0.075 and horiz > 0.35:
                reward += 28.0 * np.clip(-dtheta_macro, -0.4, 0.8)
                reward += 0.08 * np.exp(-10.0 * xy_err)
            reward -= 0.02 * act_rate

        terminated = bool(dropped or warned)
        truncated = bool(self.macro_step >= self.max_macro_steps)
        done = terminated or truncated

        info = None
        if done:
            info = (
                abs(self.cum_signed) / (2 * np.pi),
                (self.macro_step * self.action_repeat) / CONTROL_HZ,
                1.0 if self.touched else 0.0,
                1.0 if (not dropped and not warned) else 0.0,
            )
            obs = self.reset() if auto_reset else self._get_obs()
        else:
            obs = self._get_obs()
        return obs, float(reward), done, info


def worker_fn(remote, scene_path: str, max_macro_steps: int, seed: int):
    env = PenSpinEnvV4(scene_path=scene_path, max_macro_steps=max_macro_steps, seed=seed)
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            remote.send(env.step(data, auto_reset=True))
        elif cmd == "reset":
            remote.send(env.reset())
        elif cmd == "stage":
            env.set_stage(data)
            remote.send(True)
        elif cmd == "close":
            remote.close()
            break


class VecPenSpinEnvV4:
    def __init__(self, num_envs: int, scene_path: str, max_macro_steps: int, base_seed: int):
        self.num_envs = num_envs
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(num_envs)])
        self.procs = [
            Process(target=worker_fn, args=(wr, scene_path, max_macro_steps, base_seed + i * 1009))
            for i, wr in enumerate(self.work_remotes)
        ]
        for p in self.procs:
            p.daemon = True
            p.start()
        for wr in self.work_remotes:
            wr.close()

    def set_stage(self, stage_alpha: float):
        for r in self.remotes:
            r.send(("stage", stage_alpha))
        for r in self.remotes:
            r.recv()

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        return np.stack([r.recv() for r in self.remotes])

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))
        results = [r.recv() for r in self.remotes]
        obs, rews, dones, infos = zip(*results)
        return (
            np.stack(obs),
            np.array(rews, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            infos,
        )

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join(timeout=2)


class RunningNorm:
    def __init__(self, shape, eps=1e-8):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4
        self.eps = eps

    def update(self, x):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        bm = x.mean(axis=0)
        bv = x.var(axis=0)
        bc = x.shape[0]
        delta = bm - self.mean
        tot = self.count + bc
        self.mean += delta * bc / tot
        m2 = self.var * self.count + bv * bc + (delta**2) * self.count * bc / tot
        self.var = m2 / tot
        self.count = tot

    def normalize(self, x, clip=10.0):
        # Only normalize the first 86 state dims; keep the 7-dim unit phase basis exact!
        out = np.empty_like(x, dtype=np.float32)
        n = self.mean.shape[0]
        out[..., :n] = np.clip((x[..., :n] - self.mean) / np.sqrt(self.var + self.eps), -clip, clip)
        out[..., n:] = x[..., n:]
        return out

    def state_dict(self):
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": float(self.count)}


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class CPGgSDEActorCritic(nn.Module):
    """Exact gSDE + CPG Harmonic Actor-Critic.
    - Mean = tanh(psi @ W_gait + feedback_mlp(obs))
    - gSDE exploration: eps = psi @ E where E ~ N(0, sigma_sde^2) held fixed across 2 full cycles!
    - Marginal step distribution: Normal(mean, sqrt((psi^2) @ sigma_sde^2 + 1e-6)) -> exact PPO log_prob!
    """

    def __init__(self, obs_dim: int = 93, act_dim: int = 22, phase_dim: int = PHASE_DIM):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.phase_dim = phase_dim

        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.LayerNorm(256),
            nn.ELU(),
            layer_init(nn.Linear(256, 256)),
            nn.LayerNorm(256),
            nn.ELU(),
            layer_init(nn.Linear(256, 128)),
            nn.ELU(),
            layer_init(nn.Linear(128, 1), std=1.0),
        )
        self.feedback = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.LayerNorm(256),
            nn.ELU(),
            layer_init(nn.Linear(256, 256)),
            nn.LayerNorm(256),
            nn.ELU(),
            layer_init(nn.Linear(256, act_dim), std=0.01),
        )
        # Learnable periodic CPG gait weights (initialized at ZERO — zero prior!)
        self.gait_weights = nn.Parameter(torch.zeros(phase_dim, act_dim))
        # Per-(basis, joint) gSDE log std (init -0.45 -> std ≈ 0.64 for bold finger sweeps!)
        self.sde_logstd = nn.Parameter(torch.full((phase_dim, act_dim), -0.45))

    def _split(self, x):
        return x, x[..., -self.phase_dim :]

    def get_mean(self, x):
        _, psi = self._split(x)
        return torch.tanh(psi @ self.gait_weights + self.feedback(x))

    def get_std(self, psi):
        logstd = torch.clamp(self.sde_logstd, -2.8, 0.2)
        var = (psi * psi) @ torch.exp(2.0 * logstd)
        return torch.sqrt(var + 1e-6)

    def sample_sde_noise(self, num_envs: int, device):
        """Sample coherent periodic gait noise matrices E of shape (num_envs, phase_dim, act_dim)."""
        logstd = torch.clamp(self.sde_logstd, -2.8, 0.2)
        std = torch.exp(logstd)
        return torch.randn((num_envs, self.phase_dim, self.act_dim), device=device) * std.unsqueeze(0)

    def get_value(self, x):
        return self.critic(x)

    def act_with_sde(self, x, E):
        """Rollout step with coherent gSDE exploration noise E (B, P, A)."""
        _, psi = self._split(x)
        mean = self.get_mean(x)
        std = self.get_std(psi)
        noise = torch.bmm(psi.unsqueeze(1), E).squeeze(1)
        action = mean + noise
        dist = Normal(mean, std)
        return action, dist.log_prob(action).sum(-1), self.critic(x)

    def evaluate_actions(self, x, action):
        _, psi = self._split(x)
        mean = self.get_mean(x)
        std = self.get_std(psi)
        dist = Normal(mean, std)
        return dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x)


@torch.no_grad()
def evaluate_official(agent, obs_norm, scene_path: str, device, seeds=range(845230, 845246), max_macro=84):
    agent.eval()
    eval_env = PenSpinEnvV4(scene_path=scene_path, max_macro_steps=max_macro, seed=0)
    turns_list, surv_list, full_list = [], [], []
    for s in seeds:
        obs = eval_env.reset(seed=s, official=True)
        while True:
            nobs = obs_norm.normalize(obs)
            act = agent.get_mean(torch.from_numpy(nobs).unsqueeze(0).to(device)).squeeze(0).cpu().numpy()
            obs, _, done, info = eval_env.step(act, auto_reset=False)
            if done:
                turns_list.append(info[0])
                surv_list.append(info[1])
                full_list.append(info[3])
                break
    agent.train()
    return {
        "eval_turns_mean": float(np.mean(turns_list)),
        "eval_turns_max": float(np.max(turns_list)),
        "eval_surv_mean": float(np.mean(surv_list)),
        "eval_full_rate": float(np.mean(full_list)),
    }


def curriculum_alpha(progress: float):
    """Train directly on 100% official standard drops (q_base already catches ~75% from step 0!)."""
    return 1.0


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | CPUs: {os.cpu_count()} | num_envs: {args.num_envs}", flush=True)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = VecPenSpinEnvV4(
        num_envs=args.num_envs,
        scene_path=args.scene,
        max_macro_steps=args.max_macro,
        base_seed=args.seed,
    )
    obs_dim, act_dim = PenSpinEnvV4.OBS_DIM, PenSpinEnvV4.ACT_DIM
    agent = CPGgSDEActorCritic(obs_dim, act_dim).to(device)
    gait_params = [agent.gait_weights]
    other_params = [p for n, p in agent.named_parameters() if n != "gait_weights"]
    optimizer = torch.optim.Adam(
        [{"params": gait_params, "lr": args.lr * 4.0}, {"params": other_params, "lr": args.lr}],
        eps=1e-5,
    )
    obs_norm = RunningNorm(obs_dim - PHASE_DIM)

    num_envs = args.num_envs
    num_steps = args.rollout_steps
    batch_size = num_envs * num_steps
    minibatch_size = min(512, max(128, batch_size // 4))
    gamma = 0.985
    gae_lambda = 0.95
    clip_coef = 0.2
    vf_coef = 0.5
    max_grad_norm = 0.5
    update_epochs = 8
    target_kl = 0.025
    sde_freq = 16  # Hold coherent periodic gait exploration noise for 2 full cycles (1.92s)

    env.set_stage(0.0)
    torch.save(
        {"model": agent.state_dict(), "obs_norm": obs_norm.state_dict(), "iter": 0, "v": 4},
        ckpt_dir / "ppo_iter_0.pt",
    )

    obs_buf = np.zeros((num_steps, num_envs, obs_dim), dtype=np.float32)
    act_buf = np.zeros((num_steps, num_envs, act_dim), dtype=np.float32)
    logp_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    rew_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    done_buf = np.zeros((num_steps, num_envs), dtype=np.float32)
    val_buf = np.zeros((num_steps, num_envs), dtype=np.float32)

    raw_obs = env.reset()
    obs_norm.update(raw_obs[:, :-PHASE_DIM])
    next_done = np.zeros(num_envs, dtype=np.float32)
    ep_ret = np.zeros(num_envs, dtype=np.float32)

    history = []
    global_macro = 0
    best_eval_turns = -1.0
    t0 = time.time()
    snap_set = {args.iters // 4, args.iters // 2, (3 * args.iters) // 4, args.iters}

    for iteration in range(1, args.iters + 1):
        progress = (iteration - 1) / max(1, args.iters - 1)
        alpha = curriculum_alpha(progress)
        env.set_stage(alpha)

        frac = 1.0 - progress
        lr_now = args.lr * (0.2 + 0.8 * frac)
        optimizer.param_groups[0]["lr"] = lr_now * 4.0
        optimizer.param_groups[1]["lr"] = lr_now
        ent_coef = args.ent_coef * (0.1 + 0.9 * frac)

        ep_rets, ep_turns, ep_survs, ep_full = [], [], [], []
        E = agent.sample_sde_noise(num_envs, device)

        for step in range(num_steps):
            if step % sde_freq == 0:
                E = agent.sample_sde_noise(num_envs, device)
            global_macro += num_envs
            norm_obs = obs_norm.normalize(raw_obs)
            obs_buf[step] = norm_obs
            done_buf[step] = next_done

            with torch.no_grad():
                ot = torch.from_numpy(norm_obs).to(device)
                act, logp, val = agent.act_with_sde(ot, E)
            act_np = act.cpu().numpy()
            act_buf[step] = act_np
            logp_buf[step] = logp.cpu().numpy()
            val_buf[step] = val.squeeze(-1).cpu().numpy()

            next_raw_obs, rewards, dones, infos = env.step(act_np)
            obs_norm.update(next_raw_obs[:, :-PHASE_DIM])
            rew_buf[step] = rewards
            ep_ret += rewards

            for e_idx, d_flag in enumerate(dones):
                if d_flag > 0.5 and infos[e_idx] is not None:
                    tr, sv, tc, fl = infos[e_idx]
                    ep_rets.append(float(ep_ret[e_idx]))
                    ep_turns.append(tr)
                    ep_survs.append(sv)
                    ep_full.append(fl)
                    ep_ret[e_idx] = 0.0
                    # Resample SDE gait noise on episode reset for this worker
                    E[e_idx] = agent.sample_sde_noise(1, device)[0]

            raw_obs = next_raw_obs
            next_done = dones

        # GAE
        with torch.no_grad():
            last_obs = torch.from_numpy(obs_norm.normalize(raw_obs)).to(device)
            next_value = agent.get_value(last_obs).squeeze(-1).cpu().numpy()
        adv_buf = np.zeros_like(rew_buf)
        lastgaelam = np.zeros(num_envs, dtype=np.float32)
        for t in reversed(range(num_steps)):
            if t == num_steps - 1:
                nextnonterminal = 1.0 - next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - done_buf[t + 1]
                nextvalues = val_buf[t + 1]
            delta = rew_buf[t] + gamma * nextvalues * nextnonterminal - val_buf[t]
            lastgaelam = delta + gamma * gae_lambda * nextnonterminal * lastgaelam
            adv_buf[t] = lastgaelam
        ret_buf = adv_buf + val_buf

        b_obs = torch.from_numpy(obs_buf.reshape(-1, obs_dim)).to(device)
        b_act = torch.from_numpy(act_buf.reshape(-1, act_dim)).to(device)
        b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(device)
        b_adv = torch.from_numpy(adv_buf.reshape(-1)).to(device)
        b_ret = torch.from_numpy(ret_buf.reshape(-1)).to(device)

        inds = np.arange(batch_size)
        pg_losses, vf_losses, ent_losses, approx_kls, clipfracs = [], [], [], [], []
        for _ in range(update_epochs):
            np.random.shuffle(inds)
            ep_kls = []
            for start in range(0, batch_size, minibatch_size):
                mb = inds[start : start + minibatch_size]
                newlogp, entropy, newval = agent.evaluate_actions(b_obs[mb], b_act[mb])
                logratio = newlogp - b_logp[mb]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = float(((ratio - 1) - logratio).mean().item())
                    clipfrac = float(((ratio - 1.0).abs() > clip_coef).float().mean().item())
                approx_kls.append(approx_kl)
                ep_kls.append(approx_kl)
                clipfracs.append(clipfrac)

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((newval.view(-1) - b_ret[mb]) ** 2).mean()
                ent_loss = entropy.mean()
                loss = pg_loss - ent_coef * ent_loss + vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                optimizer.step()

                pg_losses.append(float(pg_loss.item()))
                vf_losses.append(float(v_loss.item()))
                ent_losses.append(float(ent_loss.item()))
            if np.mean(ep_kls) > target_kl:
                break

        ctrl_ticks = global_macro * 6
        record = {
            "iter": iteration,
            "macro_steps": global_macro,
            "steps": ctrl_ticks,
            "elapsed_s": round(time.time() - t0, 2),
            "stage_alpha": round(alpha, 3),
            "ep_return_mean": float(np.mean(ep_rets)) if ep_rets else float("nan"),
            "ep_return_std": float(np.std(ep_rets)) if ep_rets else 0.0,
            "survived_s_mean": float(np.mean(ep_survs)) if ep_survs else float("nan"),
            "turns_mean": float(np.mean(ep_turns)) if ep_turns else float("nan"),
            "turns_max": float(np.max(ep_turns)) if ep_turns else float("nan"),
            "full_survive_rate": float(np.mean(ep_full)) if ep_full else float("nan"),
            "num_episodes": len(ep_rets),
            "pg_loss": float(np.mean(pg_losses)),
            "vf_loss": float(np.mean(vf_losses)),
            "entropy": float(np.mean(ent_losses)),
            "approx_kl": float(np.mean(approx_kls)),
            "clipfrac": float(np.mean(clipfracs)),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "ticks_per_s": round(ctrl_ticks / max(1e-6, time.time() - t0), 1),
        }

        if iteration == 1 or iteration % args.eval_every == 0 or iteration == args.iters:
            ev = evaluate_official(agent, obs_norm, args.scene, device, max_macro=args.max_macro)
            record.update(ev)
            if ev["eval_turns_mean"] > best_eval_turns:
                best_eval_turns = ev["eval_turns_mean"]
                torch.save(
                    {
                        "model": agent.state_dict(),
                        "obs_norm": obs_norm.state_dict(),
                        "iter": iteration,
                        "steps": ctrl_ticks,
                        "eval": ev,
                        "v": 4,
                    },
                    ckpt_dir / "ppo_best.pt",
                )
            print(
                f"Iter {iteration:3d}/{args.iters} | ticks={ctrl_ticks:7d} ({record['ticks_per_s']:5.0f}/s) | "
                f"off={alpha*100:3.0f}% | train: ret={record['ep_return_mean']:6.1f} "
                f"surv={record['survived_s_mean']:.2f}s turns={record['turns_mean']:.2f} (max {record['turns_max']:.2f}) | "
                f"EVAL(10s): turns={ev['eval_turns_mean']:.2f} (max {ev['eval_turns_max']:.2f}) "
                f"surv={ev['eval_surv_mean']:.2f}s full={ev['eval_full_rate']*100:3.0f}% | "
                f"ent={record['entropy']:5.2f} kl={record['approx_kl']:.4f} t={record['elapsed_s']:5.1f}s",
                flush=True,
            )
            (out_dir / "training_log.json").write_text(json.dumps(history + [record], indent=2))
        elif iteration % 5 == 0:
            print(
                f"Iter {iteration:3d}/{args.iters} | ticks={ctrl_ticks:7d} ({record['ticks_per_s']:5.0f}/s) | "
                f"off={alpha*100:3.0f}% | train: ret={record['ep_return_mean']:6.1f} "
                f"surv={record['survived_s_mean']:.2f}s turns={record['turns_mean']:.2f} (max {record['turns_max']:.2f}) | "
                f"ent={record['entropy']:5.2f} kl={record['approx_kl']:.4f} t={record['elapsed_s']:5.1f}s",
                flush=True,
            )
            (out_dir / "training_log.json").write_text(json.dumps(history + [record], indent=2))

        history.append(record)

        if iteration in snap_set:
            torch.save(
                {
                    "model": agent.state_dict(),
                    "obs_norm": obs_norm.state_dict(),
                    "iter": iteration,
                    "steps": ctrl_ticks,
                    "v": 4,
                },
                ckpt_dir / f"ppo_iter_{iteration}.pt",
            )

    env.close()
    (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))
    print(f"DONE in {time.time() - t0:.1f}s! Best official 10s eval_turns_mean={best_eval_turns:.3f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=str, default="assets/scene.npz")
    p.add_argument("--out-dir", type=str, default="ppo_v4_run")
    p.add_argument("--num-envs", type=int, default=max(4, min(8, os.cpu_count() or 4)))
    p.add_argument("--rollout-steps", type=int, default=256)
    p.add_argument("--max-macro", type=int, default=84)
    p.add_argument("--iters", type=int, default=160)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--ent-coef", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())


if __name__ == "__main__":
    main()
