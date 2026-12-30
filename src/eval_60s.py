"""Evaluate trained FastTD3 dexterous pen-spinning policies over 60-second drop-catch trials in CPU MuJoCo."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from time import monotonic, sleep

import mujoco
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
CONTROL_HZ = 50
ACTION_REPEAT = 2
TICKS_60S = 60 * CONTROL_HZ
FINGERTIP_BODIES = [5, 10, 14, 18, 23]  # index, little, middle, ring, thumb tip links
OBS_DIM = 88
ACT_DIM = 22
_ST = {}


class EmpiricalNorm(nn.Module):
    def __init__(self, dim: int = OBS_DIM, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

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

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


def pen_axis(quat: np.ndarray) -> np.ndarray:
    """World-frame unit vector along the pen's long axis."""
    w, x, y, z = quat.T
    return np.stack(
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), axis=-1
    )


def reset_drop(m, d, seed: int):
    """Standard free-drop protocol: open hand (qpos=0), pen dropped from 35-65 cm above fingers."""
    rng = np.random.default_rng(seed)
    mujoco.mj_resetData(m, d)
    d.qpos[:22] = 0.0
    d.qpos[22:25] = rng.uniform([-0.115, -0.015, 0.35], [-0.085, 0.015, 0.65])
    yaw, pitch = rng.uniform([-180.0, -10.0], [180.0, 10.0])
    a, b = np.deg2rad([yaw, -pitch]) * 0.5
    u, v, cx, cz = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    d.qpos[25:] = [u * cx, -v * cz, u * cz, v * cx]
    mujoco.mj_forward(m, d)


def load_policy(ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = Actor()
    actor.load_state_dict(ckpt["actor"])
    actor.eval()
    obs_norm = EmpiricalNorm()
    obs_norm.load_state_dict(ckpt["obs_norm"])
    obs_norm.eval()
    return actor, obs_norm


def build_obs(d, q_target, cradle):
    pen_pos = d.qpos[22:25].astype(np.float32)
    tips = np.array([d.xpos[b] for b in FINGERTIP_BODIES], dtype=np.float32)
    return np.concatenate(
        [
            d.qpos[:22],
            d.qvel[:22] * 0.2,
            q_target,
            (pen_pos - cradle) * 5.0,
            pen_axis(d.qpos[25:]),
            d.qvel[22:25] * 0.5,
            d.qvel[25:28] * 0.2,
            np.linalg.norm(tips - pen_pos[None, :], axis=-1) * 4.0,
            pen_pos * 4.0,
            [-d.qvel[27] * 0.2, np.linalg.norm(d.qvel[22:24])],
        ]
    ).astype(np.float32)


def init_worker(ckpt_path: str, scene_path: str, thick: bool):
    torch.set_num_threads(1)
    actor, obs_norm = load_policy(Path(ckpt_path))
    with np.load(scene_path) as s:
        m = mujoco.MjModel.from_binary_path(
            "hand.mjb", {"hand.mjb": s["mjb_thick" if thick else "mjb"].tobytes()}
        )
        static, dynamic, speed = s["static"].copy(), s["dynamic"].copy(), float(s["speed"])
    d = mujoco.MjData(m)
    (pen_geom,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = float(m.geom_size[pen_geom, 0]), float(m.geom_size[pen_geom, 1])
    act_low = m.jnt_range[:22, 0].astype(np.float32)
    act_high = m.jnt_range[:22, 1].astype(np.float32)
    q_base = (0.48 * 0.5 * (act_low + act_high)).astype(np.float32)
    _ST.update(
        dict(
            actor=actor,
            obs_norm=obs_norm,
            m=m,
            d=d,
            static=static,
            dynamic=dynamic,
            diff=static - dynamic,
            speed=speed,
            pen_geom=pen_geom,
            r=r,
            half=half,
            act_low=act_low,
            act_high=act_high,
            q_base=q_base,
            cradle=np.array([-0.10, 0.0, 0.130], dtype=np.float32),
        )
    )


def eval_single(seed: int, window=None):
    st = _ST
    m, d = st["m"], st["d"]
    m.dof_frictionloss[:22] = st["static"]
    reset_drop(m, d, seed)
    q_target = st["q_base"].copy()
    ax0 = pen_axis(d.qpos[25:])
    prev_xy = complex(float(ax0[0]), float(ax0[1]))
    cum = 0.0
    touched = dropped = warned = False
    ticks = 0
    t_start = monotonic()

    for ti in range(TICKS_60S):
        if window is not None:
            if not window.is_running():
                return None
            sleep(max(0.0, t_start + ti / CONTROL_HZ - monotonic()))
            window.sync()
        if ti % ACTION_REPEAT == 0:
            obs = build_obs(d, q_target, st["cradle"])
            with torch.no_grad():
                act = st["actor"](st["obs_norm"](torch.from_numpy(obs).unsqueeze(0))).squeeze(0).numpy()
            q_target = 0.30 * q_target + 0.70 * np.clip(
                st["q_base"] + 0.95 * act, st["act_low"], st["act_high"]
            )
        d.ctrl[::2] = q_target
        for _ in range(4):
            m.dof_frictionloss[:22] = st["dynamic"] + st["diff"] * np.exp(
                -((d.qvel[:22] / st["speed"]) ** 2)
            )
            mujoco.mj_step(m, d)
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                warned = True
                break
            if not touched:
                c = d.contact
                if len(c.geom) > 0:
                    hand = (m.geom_bodyid[c.geom] != 0).all(axis=1)
                    if (hand & (c.geom == st["pen_geom"]).any(axis=1) & (c.dist <= 0)).any():
                        touched = True
            ax = pen_axis(d.qpos[25:])
            bottom = (
                float(d.qpos[24])
                - st["r"] * float(np.sqrt(max(0.0, 1.0 - float(ax[2]) ** 2)))
                - st["half"] * abs(float(ax[2]))
            )
            if bottom <= 0.0:
                dropped = True
                break
            xy = complex(float(ax[0]), float(ax[1]))
            cum += (np.conj(prev_xy) * xy).imag
            prev_xy = xy
        ticks = ti + 1
        if dropped or warned:
            break

    turns = abs(cum) / (2.0 * np.pi) if (touched and not warned) else 0.0
    passed = bool(touched and not dropped and not warned and turns >= 10.0)
    return seed, turns, ticks / CONTROL_HZ, passed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "fasttd3_hwm_v2_best.pt")
    p.add_argument("--scene", type=Path, default=ROOT / "assets" / "scene.npz")
    p.add_argument("--seed", type=int, default=845230)
    p.add_argument("--trials", type=int, default=128)
    p.add_argument("--thick", action="store_true", help="Evaluate zero-shot on 17.6mm (+10%) pen")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--view", action="store_true", help="Interactive 3D viewer (use mjpython on macOS)")
    args = p.parse_args()

    seeds = list(range(args.seed, args.seed + args.trials))
    if args.view:
        from mujoco import viewer

        init_worker(str(args.checkpoint), str(args.scene), args.thick)
        reset_drop(_ST["m"], _ST["d"], seeds[0])
        with viewer.launch_passive(_ST["m"], _ST["d"]) as win:
            win.cam.lookat[:] = [-0.07, 0, 0.19]
            win.cam.distance = 0.62
            win.cam.azimuth, win.cam.elevation = 27.0, -45.0
            for s in seeds:
                out = eval_single(s, window=win)
                if out is None:
                    return
                sd, tr, sv, ok = out
                print(f"seed {sd}: {tr:6.2f} effective turns | surv={sv:5.2f}s | {'PASS' if ok else 'FAIL'}", flush=True)
        return

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=init_worker,
        initargs=(str(args.checkpoint), str(args.scene), args.thick),
    ) as pool:
        results = list(pool.map(eval_single, seeds))

    for sd, tr, sv, ok in results[:16]:
        print(f"  seed {sd}: {tr:6.2f} effective turns | surv={sv:5.2f}s | {'PASS' if ok else 'FAIL'}")
    if len(results) > 16:
        print(f"  ... ({len(results) - 16} more seeds evaluated)")

    passes = [r for r in results if r[3]]
    pen_tag = "17.6mm (+10% thick)" if args.thick else "16.0mm (standard)"
    print(
        f"\n[{pen_tag}] Passed {len(passes)}/{len(results)} ({len(passes)/len(results):.1%}) | "
        f"mean_turns={np.mean([r[1] for r in results]):.2f} | "
        f"pass_mean={np.mean([r[1] for r in passes]) if passes else 0.0:.2f} | "
        f"max={np.max([r[1] for r in results]):.2f}"
    )


if __name__ == "__main__":
    main()
