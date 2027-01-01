"""Studio-Grade 60 FPS Renderer for the Unified 3-Skill Dexterous Pen-Spinning Policy.

Zero physics changes (exact ground-truth MuJoCo simulation), pure visual presentation upgrade:
  - Bright industrial-design studio lighting (warm overhead key + soft ground shadow + cool rim light)
  - Two-tone Unitree Dex5-S finish (matte ceramic white links + dark slate silicone grip pads)
  - High-contrast obsidian designer pen with Coral-Orange & Ocean-Cyan weighted end-caps + silver center ring
  - Translucent 3D comet motion-trail ribbons behind both pen tips (highlighting flat halo, 21° cone, & mid-air helix!)
  - Smooth subtle camera parallax & dynamic aerial framing at 1280x720 @ 60 FPS
  - Minimal frosted-glass editorial HUD + publication-grade 6-frame storyboard poster
"""

import argparse
from collections import deque
import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from train_freestyle_3skill import (  # noqa: E402
    ACT_DIM,
    ACTION_REPEAT,
    BASE_OBS_DIM,
    CONTROL_HZ,
    FINGERTIP_BODIES,
    NUM_SKILLS,
    OBS_DIM,
    RL_DT,
    EmpiricalNorm,
    Freestyle3Actor,
    shaft_np,
)

# Clean editorial studio palette
SKILL_META = [
    {
        "num": "01",
        "title": "Horizontal Spin",
        "short": "01  Horizontal Spin",
        "accent": (8, 165, 198),       # Ocean Cyan
        "trail_a": (0.98, 0.36, 0.22), # Coral
        "trail_b": (0.04, 0.68, 0.84), # Cyan
    },
    {
        "num": "02",
        "title": "21° Conical Spin",
        "short": "02  21° Conical Spin",
        "accent": (132, 74, 224),      # Royal Violet
        "trail_a": (0.98, 0.36, 0.22), # Coral
        "trail_b": (0.55, 0.32, 0.92), # Violet
    },
    {
        "num": "03",
        "title": "Mid-Air Spinning Toss",
        "short": "03  Mid-Air Toss",
        "accent": (16, 168, 108),      # Studio Emerald
        "trail_a": (0.98, 0.42, 0.18), # Warm Amber-Coral
        "trail_b": (0.08, 0.72, 0.46), # Emerald
    },
]


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            ("/System/Library/Fonts/Avenir Next.ttc", 0 if bold else 7),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 1 if bold else 0),
            ("/System/Library/Fonts/Helvetica.ttc", 1 if bold else 0),
        ]
        if bold
        else [
            ("/System/Library/Fonts/Avenir Next.ttc", 7),
            ("/System/Library/Fonts/HelveticaNeue.ttc", 0),
            ("/System/Library/Fonts/Helvetica.ttc", 0),
        ]
    )
    for path, idx in candidates:
        try:
            return ImageFont.truetype(path, size, index=idx)
        except Exception:
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def apply_studio_look(m: mujoco.MjModel, width: int, height: int):
    """Apply bright industrial-design studio materials & lighting without touching any physics parameters."""
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    m.vis.quality.shadowsize = 2048
    m.vis.quality.offsamples = 8

    # Soft bright studio ambient/headlight + clean mist horizon
    m.vis.headlight.active = 1
    m.vis.headlight.ambient[:] = [0.34, 0.35, 0.38]
    m.vis.headlight.diffuse[:] = [0.54, 0.55, 0.58]
    m.vis.headlight.specular[:] = [0.32, 0.34, 0.38]
    m.vis.rgba.fog[:] = [0.89, 0.92, 0.96, 1.0]
    m.vis.rgba.haze[:] = [0.89, 0.92, 0.96, 1.0]
    m.vis.map.fogstart = 1.05
    m.vis.map.fogend = 2.45

    # Soft studio porcelain-slate floor (clean glare-free stage with zero distracting cast shadow)
    m.geom_rgba[0] = [0.84, 0.87, 0.91, 1.0]

    # Two-tone Unitree Dex5-S industrial hand finish
    for g in range(1, m.ngeom - 1):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "silicone" in nm:
            m.geom_rgba[g] = [0.21, 0.25, 0.32, 1.0]  # matte dark-slate tactile silicone
        elif "palm" in nm or "imu" in nm:
            m.geom_rgba[g] = [0.76, 0.80, 0.85, 1.0]  # brushed titanium palm housing
        else:
            m.geom_rgba[g] = [0.92, 0.94, 0.97, 1.0]  # pearl-white robotic finger shells

    # Obsidian carbon pen shaft (colored end-caps & silver ring added via visual overlay geoms)
    m.geom_rgba[m.ngeom - 1] = [0.12, 0.15, 0.20, 1.0]


def decorate_studio_scene(scn: mujoco.MjvScene, pen_pos: np.ndarray, ax: np.ndarray, trail_a: deque, trail_b: deque, sk: int, is_airborne: bool):
    """Inject studio key/rim lights, subtle studio floor grid, coaxial designer pen end-caps, and silky 3D motion trails."""
    scn.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
    scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0

    # Balanced two-light studio rig: warm soft overhead key + cool fill/rim (no floor cast shadow!)
    scn.nlight = 2
    L0 = scn.lights[0]
    L0.pos[:] = [0.24, -0.34, 0.95]
    L0.dir[:] = [-0.28, 0.32, -0.90]
    L0.ambient[:] = [0.30, 0.31, 0.34]
    L0.diffuse[:] = [0.54, 0.54, 0.53]
    L0.specular[:] = [0.34, 0.34, 0.34]
    L0.castshadow = 0
    L0.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL

    L1 = scn.lights[1]
    L1.pos[:] = [-0.55, 0.45, 0.55]
    L1.dir[:] = [0.55, -0.45, -0.38]
    L1.ambient[:] = [0.18, 0.19, 0.22]
    L1.diffuse[:] = [0.34, 0.38, 0.45]
    L1.specular[:] = [0.22, 0.26, 0.32]
    L1.castshadow = 0
    L1.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL

    def add_seg(p0, p1, rad, rgba, geom_type=mujoco.mjtGeom.mjGEOM_CAPSULE, decor=True):
        if scn.ngeom >= scn.maxgeom - 2:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g,
            geom_type,
            np.zeros(3),
            np.zeros(3),
            np.eye(3).ravel(),
            np.array(rgba, dtype=np.float32),
        )
        mujoco.mjv_connector(
            g,
            geom_type,
            float(rad),
            np.asarray(p0, dtype=np.float64),
            np.asarray(p1, dtype=np.float64),
        )
        g.category = int(mujoco.mjtCatBit.mjCAT_DECOR if decor else mujoco.mjtCatBit.mjCAT_DYNAMIC)
        scn.ngeom += 1

    # Subtle wide studio floor grid (12 cm spacing, delicate contrast fading into horizon mist)
    grid_c = [0.68, 0.73, 0.80, 0.38]
    for gx in np.linspace(-1.44, 1.20, 23):
        add_seg([gx, -1.44, 0.0003], [gx, 1.44, 0.0003], 0.00042, grid_c, mujoco.mjtGeom.mjGEOM_CYLINDER, decor=True)
    for gy in np.linspace(-1.44, 1.44, 25):
        add_seg([-1.44, gy, 0.0003], [1.20, gy, 0.0003], 0.00042, grid_c, mujoco.mjtGeom.mjGEOM_CYLINDER, decor=True)

    # Pixel-exact coaxial designer pen end-caps + brushed silver center ring (flush with 8.0mm pen radius!)
    add_seg(pen_pos + 0.088 * ax, pen_pos + 0.115 * ax, 0.00835, [0.98, 0.35, 0.21, 1.0], mujoco.mjtGeom.mjGEOM_CAPSULE, decor=False)
    add_seg(pen_pos - 0.115 * ax, pen_pos - 0.088 * ax, 0.00835, [0.03, 0.67, 0.85, 1.0], mujoco.mjtGeom.mjGEOM_CAPSULE, decor=False)
    add_seg(pen_pos - 0.009 * ax, pen_pos + 0.009 * ax, 0.00825, [0.89, 0.91, 0.95, 1.0], mujoco.mjtGeom.mjGEOM_CYLINDER, decor=False)

    # Silky flush-joint 3D comet motion-trail ribbons behind both pen tips (CYLINDER avoids double-alpha joint beads!)
    meta = SKILL_META[sk]
    ca = meta["trail_a"]
    cb = meta["trail_b"]
    n_t = len(trail_a)
    if n_t >= 2:
        pts_a = list(trail_a)
        pts_b = list(trail_b)
        for i in range(n_t - 1):
            frac = (i + 1) / float(n_t)
            alpha = (frac ** 1.9) * (0.72 if is_airborne else 0.54)
            rad = 0.0010 + 0.0023 * frac
            if np.linalg.norm(pts_a[i + 1] - pts_a[i]) > 1e-4:
                add_seg(pts_a[i], pts_a[i + 1], rad, [ca[0], ca[1], ca[2], alpha], mujoco.mjtGeom.mjGEOM_CYLINDER, decor=True)
            if np.linalg.norm(pts_b[i + 1] - pts_b[i]) > 1e-4:
                add_seg(pts_b[i], pts_b[i + 1], rad, [cb[0], cb[1], cb[2], alpha], mujoco.mjtGeom.mjGEOM_CYLINDER, decor=True)


def draw_frosted_hud(
    rgb_img: Image.Image,
    sk: int,
    t_sec: float,
    seg_prog: float,
    detail_text: str,
    is_airborne: bool,
    slomo_label: str = "",
) -> Image.Image:
    """Render minimal Apple-Keynote style frosted-glass floating pills over the 3D frame."""
    w, h = rgb_img.size
    base = rgb_img.convert("RGBA")
    blurred = base.filter(ImageFilter.GaussianBlur(radius=10))
    meta = SKILL_META[sk]
    accent = meta["accent"]

    f_num = load_font(17, bold=True)
    f_title = load_font(22, bold=True)
    f_detail = load_font(16, bold=False)
    f_pill = load_font(14, bold=True)
    f_badge = load_font(14, bold=True)

    def paste_glass_card(x0, y0, x1, y1, radius=16, fill=(255, 255, 255, 198), border=(205, 214, 226, 210)):
        nonlocal base
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=255)
        base = Image.composite(blurred, base, mask)
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        dr.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=fill, outline=border, width=1)
        base = Image.alpha_composite(base, ov)

    # 1. Top-left floating frosted title + metric card
    cx0, cy0, cx1, cy1 = 26, 22, 468, 102
    paste_glass_card(cx0, cy0, cx1, cy1, radius=16)
    dr = ImageDraw.Draw(base)
    # Accent pill badge ("01" / "02" / "03")
    dr.rounded_rectangle([cx0 + 14, cy0 + 14, cx0 + 54, cy0 + 44], radius=9, fill=accent + (255,))
    dr.text((cx0 + 23, cy0 + 17), meta["num"], fill=(255, 255, 255, 255), font=f_num)
    dr.text((cx0 + 66, cy0 + 13), meta["title"], fill=(18, 26, 38, 255), font=f_title)
    dr.text((cx0 + 16, cy0 + 54), detail_text, fill=(68, 82, 102, 255), font=f_detail)

    # 2. Optional top-right live status pill (Airborne / Slow-Mo)
    if slomo_label:
        sx0, sy0, sx1, sy1 = w - 390, 22, w - 26, 66
        paste_glass_card(sx0, sy0, sx1, sy1, radius=14, fill=(24, 32, 46, 218), border=(255, 185, 65, 230))
        dr = ImageDraw.Draw(base)
        dr.ellipse([sx0 + 14, sy0 + 16, sx0 + 26, sy0 + 28], fill=(255, 185, 65, 255))
        dr.text((sx0 + 36, sy0 + 12), slomo_label, fill=(255, 232, 180, 255), font=f_badge)
    elif is_airborne:
        ax0, ay0, ax1, ay1 = w - 208, 22, w - 26, 62
        paste_glass_card(ax0, ay0, ax1, ay1, radius=14, fill=(16, 168, 108, 228), border=(255, 255, 255, 200))
        dr = ImageDraw.Draw(base)
        dr.ellipse([ax0 + 14, ay0 + 14, ax0 + 25, ay0 + 25], fill=(255, 255, 255, 255))
        dr.text((ax0 + 34, ay0 + 10), "MID-AIR SPIN", fill=(255, 255, 255, 255), font=f_badge)

    # 3. Bottom-center floating 3-skill timeline dock (proper alpha compositing + crisp white active text!)
    dock_w = 690
    dx0 = (w - dock_w) // 2
    dy0 = h - 68
    dx1 = dx0 + dock_w
    dy1 = h - 20
    paste_glass_card(dx0, dy0, dx1, dy1, radius=15, fill=(255, 255, 255, 205), border=(198, 210, 224, 220))
    ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    odr = ImageDraw.Draw(ov)
    seg_w = (dock_w - 16) / 3.0
    for j in range(3):
        px0 = int(dx0 + 8 + j * seg_w) + 3
        px1 = int(dx0 + 8 + (j + 1) * seg_w) - 3
        py0, py1 = dy0 + 6, dy1 - 6
        c_j = SKILL_META[j]["accent"]
        if j == sk:
            odr.rounded_rectangle([px0, py0, px1, py1], radius=10, fill=c_j + (242,))
            # Clean subtle track + bright white progress fill at bottom of active pill
            odr.rounded_rectangle([px0 + 12, py1 - 6, px1 - 12, py1 - 3], radius=2, fill=(255, 255, 255, 75))
            bar_x1 = int(px0 + 12 + (px1 - px0 - 24) * min(1.0, max(0.0, seg_prog)))
            odr.rounded_rectangle([px0 + 12, py1 - 6, max(px0 + 16, bar_x1), py1 - 3], radius=2, fill=(255, 255, 255, 245))
            txt_c = (255, 255, 255, 255)
        else:
            odr.rounded_rectangle([px0, py0, px1, py1], radius=10, fill=(230, 237, 246, 150))
            txt_c = (94, 110, 130, 255)
        odr.text((px0 + 16, py0 + 6), SKILL_META[j]["short"], fill=txt_c, font=f_pill)
    base = Image.alpha_composite(base, ov)

    return base.convert("RGB")


def load_policy(ckpt_path: Path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    actor = Freestyle3Actor(OBS_DIM, ACT_DIM)
    actor.load_state_dict(ck["actor"])
    actor.eval()
    obs_norm = EmpiricalNorm(BASE_OBS_DIM)
    obs_norm.load_state_dict(ck["obs_norm"])
    obs_norm.eval()
    return actor, obs_norm, ck


def rollout_studio_combo(actor, obs_norm, scene_path: Path, seed: int, seg_secs: float = 4.0, width: int = 1280, height: int = 720, fps: int = 60):
    with np.load(scene_path) as s:
        m = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": s["mjb"].tobytes()})
        static, dynamic, speed = s["static"].copy(), s["dynamic"].copy(), float(s["speed"])
    diff = static - dynamic
    apply_studio_look(m, width, height)
    d = mujoco.MjData(m)
    (pen_geom,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = float(m.geom_size[pen_geom, 0]), float(m.geom_size[pen_geom, 1])
    act_low, act_high = m.jnt_range[:22, 0].astype(np.float32), m.jnt_range[:22, 1].astype(np.float32)
    q_base = (0.48 * 0.5 * (act_low + act_high)).astype(np.float32)
    cradle = np.array([-0.10, 0.0, 0.130], dtype=np.float32)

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

    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()

    seg_steps = int(round(seg_secs / RL_DT))
    total_steps = seg_steps * 3
    substeps_per_rl = ACTION_REPEAT * 4
    sim_hz = CONTROL_HZ * 4
    q_target = q_base.copy()
    ax0 = shaft_np(d.qpos[25:])
    prev_xy = complex(float(ax0[0]), float(ax0[1]))
    dropped = False

    seg_signed = [0.0, 0.0, 0.0]
    cone_tilts = []
    air_pending = 0.0
    air_steps = 0
    toss_pz = 0.0
    toss_spin = 0.0
    last_spin_deg = 0.0
    air_catches = 0
    toss_records = []
    cur_toss_start_sub = None

    trail_a = deque(maxlen=36)
    trail_b = deque(maxlen=36)
    raw_frames = []
    hud_frames = []
    frame_meta = []
    sub_idx = 0
    next_frame_idx = 0
    prev_sk = 0

    # Smoothly interpolated camera target state
    cam_look_z = 0.145
    cam_dist = 0.46
    cam_elev = -34.0

    def capture(sk_cur: int, t_cur: float, seg_prog: float):
        nonlocal cam_look_z, cam_dist, cam_elev, prev_sk
        if sk_cur != prev_sk:
            trail_a.clear()
            trail_b.clear()
            prev_sk = sk_cur

        # Sync forward kinematics so d.geom_xpos & d.geom_xmat match d.qpos with 100% pixel accuracy!
        mujoco.mj_kinematics(m, d)
        pen_c = d.geom_xpos[pen_geom].copy()
        pen_ax = d.geom_xmat[pen_geom].reshape(3, 3)[:, 2].copy()
        tilt_f = float(np.degrees(np.arcsin(np.clip(abs(float(pen_ax[2])), 0.0, 1.0))))
        tips_f = np.array([d.xpos[b] for b in FINGERTIP_BODIES], dtype=np.float32)
        min_td_f = float(np.min(np.linalg.norm(tips_f - pen_c[None, :], axis=-1)))
        air_live = (sk_cur == 2) and (min_td_f > 0.045) and (float(pen_c[2]) > 0.155)

        # Smooth dynamic camera: lower dramatic angle & slightly taller framing during Aerials!
        tgt_z = 0.172 if sk_cur == 2 else (0.152 if sk_cur == 1 else 0.142)
        tgt_dist = 0.50 if sk_cur == 2 else 0.45
        tgt_elev = -23.0 if sk_cur == 2 else (-31.0 if sk_cur == 1 else -36.0)
        cam_look_z = 0.94 * cam_look_z + 0.06 * tgt_z
        cam_dist = 0.94 * cam_dist + 0.06 * tgt_dist
        cam_elev = 0.94 * cam_elev + 0.06 * tgt_elev

        cam.lookat[:] = [-0.088, 0.0, cam_look_z]
        cam.distance = cam_dist
        cam.azimuth = 26.0 + 10.0 * (t_cur / (seg_secs * 3.0))
        cam.elevation = cam_elev

        renderer.update_scene(d, camera=cam)
        decorate_studio_scene(renderer.scene, pen_c, pen_ax, trail_a, trail_b, sk_cur, air_live)
        raw_img = Image.fromarray(renderer.render())

        if sk_cur == 0:
            detail = f"{-seg_signed[0]/(2*np.pi):4.2f} turns   ·   tilt {tilt_f:3.1f}°   ·   {t_cur:4.1f}s"
        elif sk_cur == 1:
            detail = f"{-seg_signed[1]/(2*np.pi):4.2f} turns   ·   tilt {tilt_f:4.1f}°   ·   {t_cur:4.1f}s"
        else:
            sp_now = abs(toss_spin) * 180.0 / np.pi if air_live else last_spin_deg
            detail = f"{air_catches} catches   ·   z = {float(pen_c[2])*100:4.1f} cm   ·   {sp_now:3.0f}° air spin"

        hud_img = draw_frosted_hud(raw_img, sk_cur, t_cur, seg_prog, detail, air_live)
        raw_frames.append(raw_img)
        hud_frames.append(hud_img)
        frame_meta.append({
            "sub": sub_idx,
            "sk": sk_cur,
            "t": t_cur,
            "tilt": tilt_f,
            "z": float(pen_c[2]) * 100.0,
            "air": air_live,
            "turns": -seg_signed[sk_cur] / (2.0 * np.pi),
            "catches": air_catches,
            "detail": detail,
            "seg_prog": seg_prog,
        })

    for step_i in range(total_steps):
        sk = step_i // seg_steps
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
        with torch.no_grad():
            act = actor(obs_norm(torch.from_numpy(obs).unsqueeze(0))).squeeze(0).numpy()
        q_target = 0.30 * q_target + 0.70 * np.clip(q_base + 0.95 * act, act_low, act_high)
        d.ctrl[::2] = q_target

        dtheta_step = 0.0
        for sub_i in range(substeps_per_rl):
            # Sample silky 100 Hz comet trail points right from synced geom kinematics
            if sub_idx % 2 == 0 and (sub_idx / sim_hz) > 0.42:
                if sk != prev_sk:
                    trail_a.clear()
                    trail_b.clear()
                    prev_sk = sk
                mujoco.mj_kinematics(m, d)
                pc_t = d.geom_xpos[pen_geom]
                pax_t = d.geom_xmat[pen_geom].reshape(3, 3)[:, 2]
                trail_a.append(pc_t + 0.114 * pax_t)
                trail_b.append(pc_t - 0.114 * pax_t)

            target_sub = int(round(next_frame_idx * sim_hz / fps))
            while sub_idx >= target_sub and next_frame_idx < int(round(total_steps * RL_DT * fps)):
                seg_p = ((step_i % seg_steps) + sub_i / substeps_per_rl) / max(1, seg_steps)
                capture(sk, sub_idx / sim_hz, min(1.0, seg_p))
                next_frame_idx += 1
                target_sub = int(round(next_frame_idx * sim_hz / fps))

            m.dof_frictionloss[:22] = dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2))
            mujoco.mj_step(m, d)
            sub_idx += 1
            if d.warning.number.any() or not np.isfinite(d.qpos).all():
                dropped = True
                break
            ax = shaft_np(d.qpos[25:])
            bottom = float(d.qpos[24]) - r * float(np.sqrt(max(0.0, 1.0 - float(ax[2]) ** 2))) - half * abs(float(ax[2]))
            if bottom <= 0.0:
                dropped = True
                break
            xy = complex(float(ax[0]), float(ax[1]))
            dt_sub = (np.conj(prev_xy) * xy).imag
            seg_signed[sk] += dt_sub
            dtheta_step += dt_sub
            prev_xy = xy

        if dropped:
            break

        if sk == 1:
            cone_tilts.append(float(np.degrees(np.arcsin(np.clip(abs(float(shaft_np(d.qpos[25:])[2])), 0.0, 1.0)))))
        if sk == 2:
            pen_p = d.qpos[22:25]
            min_td2 = float(np.min([np.linalg.norm(d.xpos[b] - pen_p) for b in FINGERTIP_BODIES]))
            if min_td2 > 0.045 and pen_p[2] > 0.155:
                if air_steps == 0:
                    cur_toss_start_sub = max(0, sub_idx - 16)
                air_steps += 1
                air_pending = min(32.0, air_pending + 4.0)
                toss_pz = max(toss_pz, float(pen_p[2]))
                toss_spin += -dtheta_step
            elif min_td2 < 0.042 and pen_p[2] < 0.152 and air_steps >= 2:
                air_catches += 1
                last_spin_deg = abs(toss_spin) * 180.0 / np.pi
                toss_records.append({
                    "start_sub": cur_toss_start_sub or 0,
                    "end_sub": sub_idx + 12,
                    "peak_z_cm": round(toss_pz * 100.0, 1),
                    "air_spin_deg": round(last_spin_deg, 1),
                })
                air_steps = 0
                air_pending = 0.0
                toss_pz = 0.0
                toss_spin = 0.0
                cur_toss_start_sub = None
        else:
            air_steps = 0
            air_pending = 0.0
            toss_pz = 0.0
            toss_spin = 0.0

    renderer.close()
    return raw_frames, hud_frames, frame_meta, toss_records


def build_editorial_keyframe_poster(raw_frames, meta, out_png: Path, fps: int):
    """Compose a clean, high-resolution publication-grade 3-skill storyboard poster."""
    # Pick 2 iconic moments per skill (total 6 crisp 16:9 studio frames)
    chosen = []
    captions = []
    for sk in range(3):
        idxs = [i for i, m_i in enumerate(meta) if m_i["sk"] == sk]
        if not idxs:
            continue
        if sk == 0:
            i1 = idxs[int(len(idxs) * 0.42)]
            i2 = idxs[int(len(idxs) * 0.78)]
            chosen.extend([i1, i2])
            captions.extend([
                f"t = {meta[i1]['t']:.2f}s  ·  {meta[i1]['turns']:.2f} turns (flat {meta[i1]['tilt']:.1f}°)",
                f"t = {meta[i2]['t']:.2f}s  ·  {meta[i2]['turns']:.2f} turns (full-speed halo)",
            ])
        elif sk == 1:
            i1 = idxs[int(len(idxs) * 0.38)]
            i2 = max(idxs[int(len(idxs) * 0.45):], key=lambda i: meta[i]["tilt"])
            chosen.extend([i1, i2])
            captions.extend([
                f"t = {meta[i1]['t']:.2f}s  ·  {meta[i1]['turns']:.2f} turns @ {meta[i1]['tilt']:.1f}° tilt",
                f"t = {meta[i2]['t']:.2f}s  ·  {meta[i2]['turns']:.2f} turns @ {meta[i2]['tilt']:.1f}° peak cone",
            ])
        else:
            # Pick highest clean mid-air frame + its crisp catch frame!
            air_idxs = [i for i in idxs if meta[i]["air"]]
            pk = max(air_idxs if air_idxs else idxs, key=lambda i: meta[i]["z"])
            catch_i = min(idxs[-1], pk + int(round(0.28 * fps)))
            chosen.extend([pk, catch_i])
            captions.extend([
                f"t = {meta[pk]['t']:.2f}s  ·  Mid-air peak z = {meta[pk]['z']:.1f} cm (zero contact)",
                f"t = {meta[catch_i]['t']:.2f}s  ·  Clean palm re-catch (catch #{meta[catch_i]['catches']})",
            ])

    # Poster canvas: clean tight light editorial gallery (1920 x 1044 — balanced 44px margins!)
    pw, ph = 1920, 1044
    canvas = Image.new("RGBA", (pw, ph), (244, 247, 251, 255))
    dr = ImageDraw.Draw(canvas)

    f_h1 = load_font(34, bold=True)
    f_sub = load_font(18, bold=False)
    f_sec = load_font(20, bold=True)
    f_sec_sub = load_font(15, bold=False)
    f_cap = load_font(15, bold=True)

    # Top title block
    dr.text((54, 34), "Zero-Demo Multi-Skill Dexterous Pen Spinning", fill=(16, 24, 38, 255), font=f_h1)
    dr.text(
        (54, 80),
        "One single neural controller executing three distinct tricks in one seamless 12-second sequence — learned purely from physics and reward design.",
        fill=(92, 106, 126, 255),
        font=f_sub,
    )
    dr.line([(54, 118), (pw - 54, 118)], fill=(218, 226, 236, 255), width=2)

    # 3 vertical columns (1 column per skill, 2 stacked 16:9 frames per column!)
    col_w = 576
    col_gap = 42
    start_x = 54
    top_y = 142
    card_w = col_w
    img_w, img_h = col_w, int(round(col_w * 9 / 16))  # 576 x 324

    col_subtitles = [
        "~75 RPM flat open-palm relay",
        "21° palm-clearing conical sweep",
        "Zero-contact spinning toss & re-catch",
    ]

    for col_i in range(3):
        x0 = start_x + col_i * (col_w + col_gap)
        meta_c = SKILL_META[col_i]
        acc = meta_c["accent"]

        # Column header badge + title
        dr.rounded_rectangle([x0, top_y, x0 + 44, top_y + 34], radius=9, fill=acc + (255,))
        dr.text((x0 + 10, top_y + 4), meta_c["num"], fill=(255, 255, 255, 255), font=load_font(18, bold=True))
        dr.text((x0 + 56, top_y + 1), meta_c["title"], fill=(18, 26, 38, 255), font=f_sec)
        dr.text((x0 + 56, top_y + 28), col_subtitles[col_i], fill=(100, 114, 134, 255), font=f_sec_sub)

        # Two stacked rounded 16:9 image cards
        for row_i in range(2):
            idx_pos = col_i * 2 + row_i
            fi = chosen[idx_pos]
            y0 = top_y + 68 + row_i * (img_h + 74)

            # Soft drop shadow behind card
            sh = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
            ImageDraw.Draw(sh).rounded_rectangle(
                [x0 + 2, y0 + 6, x0 + card_w + 2, y0 + img_h + 44],
                radius=16,
                fill=(25, 40, 65, 28),
            )
            sh = sh.filter(ImageFilter.GaussianBlur(radius=8))
            canvas = Image.alpha_composite(canvas, sh)
            dr = ImageDraw.Draw(canvas)

            # White card container
            dr.rounded_rectangle(
                [x0, y0, x0 + card_w, y0 + img_h + 42],
                radius=16,
                fill=(255, 255, 255, 255),
                outline=(218, 226, 236, 255),
                width=1,
            )

            # Crop slightly into center so hand & pen trails fill each card heroically!
            im_src = raw_frames[fi]
            sw, sh_i = im_src.size
            crop_box = (int(sw * 0.10), int(sh_i * 0.08), int(sw * 0.90), int(sh_i * 0.88))
            tile = im_src.crop(crop_box).resize((img_w, img_h), Image.Resampling.LANCZOS).convert("RGBA")

            # Round top corners of tile
            tmask = Image.new("L", (img_w, img_h), 0)
            tdr = ImageDraw.Draw(tmask)
            tdr.rounded_rectangle([0, 0, img_w, img_h + 20], radius=15, fill=255)
            canvas.paste(tile, (x0, y0), tmask)
            dr = ImageDraw.Draw(canvas)

            # Crisp caption strip at bottom of card
            dr.ellipse([x0 + 16, y0 + img_h + 15, x0 + 26, y0 + img_h + 25], fill=acc + (255,))
            dr.text((x0 + 36, y0 + img_h + 10), captions[idx_pos], fill=(42, 54, 72, 255), font=f_cap)

    canvas.convert("RGB").save(out_png, quality=95)
    print(f"Saved editorial poster {out_png} ({pw}x{ph})")


def write_mp4(frames, out_path: Path, fps: int = 60):
    w, h = frames[0].size
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "16", "-preset", "medium", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(err.decode())
    print(f"Saved {out_path} ({len(frames)} frames @ {fps}fps)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default=str(ROOT / "checkpoints" / "freestyle_3skill_best.pt"))
    p.add_argument("--seed", type=int, default=845243)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    args = p.parse_args()

    scene = ROOT / "assets" / "scene.npz"
    assets = ROOT / "assets"
    actor, obs_norm, _ = load_policy(Path(args.ckpt))

    print(f"Rendering Studio-Grade {args.width}x{args.height} @ {args.fps}fps 3-Skill Combo for seed {args.seed}...")
    raw_frames, hud_frames, meta, tosses = rollout_studio_combo(
        actor, obs_norm, scene, seed=args.seed, seg_secs=4.0, width=args.width, height=args.height, fps=args.fps
    )

    out_frames = list(hud_frames)
    # Append crisp 0.33x slow-motion replay of the single best mid-air spinning toss!
    if tosses:
        best_t = max(tosses, key=lambda t: t["air_spin_deg"] + 4.0 * t["peak_z_cm"])
        clip_idxs = [i for i, m_i in enumerate(meta) if best_t["start_sub"] - 10 <= m_i["sub"] <= best_t["end_sub"] + 12]
        slomo_txt = f"0.33x SLOW-MO  ·  {best_t['peak_z_cm']:.1f} cm  ·  {best_t['air_spin_deg']:.0f}° AIR SPIN"
        for ci in clip_idxs:
            m_i = meta[ci]
            im = draw_frosted_hud(raw_frames[ci], m_i["sk"], m_i["t"], m_i["seg_prog"], m_i["detail"], m_i["air"], slomo_label=slomo_txt)
            for _ in range(3):
                out_frames.append(im)

    write_mp4(out_frames, assets / "freestyle_3skill_demo.mp4", fps=args.fps)
    build_editorial_keyframe_poster(raw_frames, meta, assets / "freestyle_3skill_keyframes.png", fps=args.fps)

    # Save 3 crisp sample frames for quick visual QA
    qa_dir = Path("/Users/songlunzhou/.gemini/antigravity/brain/5f156610-57c9-4bac-99dd-8488ea44d7e8/scratch")
    for idx_q, name_q in [(180, "qa_s1_cw.png"), (420, "qa_s2_cone.png"), (len(out_frames) - 45, "qa_s3_slomo.png")]:
        out_frames[min(len(out_frames) - 1, idx_q)].save(qa_dir / name_q)
    print("Saved 3 QA video frames.")


if __name__ == "__main__":
    main()
