# Dexterous Hand Free-Drop Pen Spinning with Pure RL (FastTD3 + MuJoCo Warp)

Training a 22-DoF **Unitree Dex5-S** dexterous robotic hand completely **from scratch with pure model-free reinforcement learning** (zero human demonstrations, zero reference motion clips) to catch a randomly falling pen and spin it continuously at **~72.7 revolutions per minute**.

![FastTD3 HWM v2 High-Speed Pen Spinning Keyframes](assets/fasttd3_spin_keyframes.png)

## 1. Task Definition

The task is **free-drop dexterous pen spinning** in MuJoCo physics simulation using the system-identified 22-joint **Unitree Dex5-S** right hand (fixed wrist, palm facing upward):

| Parameter | Specification |
| --- | --- |
| **Hand** | Unitree Dex5-S right hand, 22 actuated finger joints with calibrated per-joint Stribeck friction, starting from `qpos = 0` (flat open palm) at rest |
| **Pen** | Rigid cylinder, length `230 mm`, diameter `16.0 mm` (and `17.6 mm` `+10%` thick variant for zero-shot generalization), mass `35 g`, released from rest |
| **Initial Drop Pose** | Center uniformly sampled from `x ∈ [-0.115, -0.085] m`, `y ∈ [-0.015, 0.015] m`, `z ∈ [0.35, 0.65] m`; yaw `∈ [-180°, 180°]`, pitch `∈ [-10°, 10°]` |
| **Simulation** | Physics at `200 Hz` (`dt = 5 ms`), position actuator targets updated at `50 Hz` (`20 ms`) |
| **Success Criterion** | Over a full **60-second** rollout: the hand touches the pen, neither end of the pen touches the floor (`z > 0`), no solver warnings occur, and net horizontal effective turns `≥ 10` |
| **Effective Turns Metric** | Every `5 ms`, take the world-frame unit pen axis `u_t`; accumulate the signed cross-product `u_{t-1,x} u_{t,y} - u_{t-1,y} u_{t,x}` and compute `|sum| / (2π)` (back-and-forth wobbling cancels out; vertical tilting contributes near zero) |

---

## 2. Method: GPU-Parallel FastTD3 + High-Water-Mark Reward

Learning 22-DoF catch-and-spin from scratch without human demonstrations faces three major hurdles: **(1)** low CPU simulation throughput, **(2)** reward hacking (freezing the pen to survive, dropping to avoid penalties, or wobbling back and forth), and **(3)** high value variance in contact-rich physics. We address all three in [`src/train_fasttd3.py`](src/train_fasttd3.py):

1. **70× GPU Physics Parallelization (`MuJoCo Warp 3.15.0`)**:
   - Compiled the MuJoCo model and Stribeck friction step into a CUDA Graph running **1,024 parallel environments** directly on a single Tesla T4 GPU (`~44k` 50 Hz ticks/s), enabling **96M physics substeps** in ~46 minutes.
2. **Off-Policy FastTD3 with Calibrated C51 Distributional Critics**:
   - Twin C51 distributional Q-networks (`101` atoms, `v_min = -10, v_max = 350`) with initial output logits calibrated around `Q ≈ 25` to eliminate warm-start overestimation.
   - Mixed per-environment exploration noise (`σ_i ~ LogUniform(0.05, 0.35)` across 1,024 envs) + `512k`-transition GPU ring replay buffer + `4096` large-batch updates at `25 Hz` (`action_repeat = 2`, EMA-smoothed residual targets around an open-cupped base pose).
3. **High-Water-Mark (HWM) Net Rotation Reward**:
   - To completely eliminate back-and-forth wobble reward hacking, we track each episode's running maximum cumulative clockwise rotation `θ_max = max_{τ ≤ t} θ_τ` and reward only **record-breaking net progress**:
     $$\Delta_{\text{hwm}, t} = \max(0,\; \theta_t - \theta_{\max, t-1})$$
   - Combined with bounded non-negative alignment (`exp(-4 |a_z|)`), palm centering, anti-throw linear velocity regularization, and action smoothness.

---

## 3. Experimental Results

All final evaluations are run on **CPU MuJoCo 3.15.0** over the full **60-second** horizon (`src/eval_60s.py`):

### Algorithm Progression (Drop-Catch Evaluation)

| Stage | Algorithm & Key Design | Physics Budget | 10s Eval Turns (Mean / Max) | 10s No-Drop Rate | 60s Official Benchmark |
| --- | --- | ---: | ---: | ---: | --- |
| Stage 1 | CPU gSDE + CPG PPO (`src/train_ppo_gsde.py`) | 983k ticks (~4M substeps) | 0.30 / 0.65 | 25.0% (4/16) | — |
| Stage 2 | GPU FastTD3 Run 1 (512 envs, HORA reward) | 12M ticks (48M substeps) | 0.60 / 1.19 | 93.8% (15/16) | 14/16 full 60s, 2.34 mean / 3.11 max turns |
| **Stage 3** | **GPU FastTD3 HWM v2 (1,024 envs, calibrated C51 + HWM)** | **24M ticks (96M substeps)** | **11.81 / 12.89** | **100.0% (16/16)** | **117/128 (91.4%) PASS · 72.74 pass-mean / 74.28 max turns** |

### Full 60-Second Evaluation Summary (`checkpoints/fasttd3_hwm_v2_best.pt`)

| Benchmark | Seeds | Pass Rate (60s & ≥10 turns) | Overall Mean Turns | Passing Mean Turns | Max Turns (60s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **Standard Pen (`16.0 mm`)** | `845230–845245` (16 seeds) | **15 / 16 (93.8%)** | 70.21 | 72.83 | 74.12 |
| **Standard Pen (`16.0 mm`)** | `845230–845357` (all 128 seeds) | **117 / 128 (91.4%)** | 67.91 | **72.74** | **74.28** |
| **Zero-Shot Thick Pen (`17.6 mm`, +10%)** | `845230–845261` (32 seeds) | **31 / 32 (96.9%)** | 72.34 | **73.44** | **74.95** |

![FastTD3 HWM v2 Training Curves](assets/training_curves.png)

> Notice the sharp **phase transition** around `4M–6M` ticks where the policy discovers continuous multi-finger gaiting and jumps from `~1` turn/10s to `~12` turns/10s (`> 72` turns/min).

---

## 4. Demos & Interactive Report

- **HD Demo Video (15s, `seed 845245`)**: [`assets/fasttd3_spin_demo.mp4`](assets/fasttd3_spin_demo.mp4)
- **4-Stage RL Evolution Video (Random → PPO v4 → FastTD3 Run 1 → FastTD3 HWM v2)**: [`assets/fasttd3_evolution.mp4`](assets/fasttd3_evolution.mp4)
- **Detailed Study Report (Chinese, with RL glossary & visualizations)**: Open [`docs/report.html`](docs/report.html) locally in any browser.

---

## 5. Quick Start

### Environment Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Evaluate the Pretrained Policy (60s Official Benchmark)

```bash
# Evaluate on all 128 standard 16.0mm drop seeds
python src/eval_60s.py --trials 128

# Zero-shot generalization test on the 17.6mm (+10% thicker) pen
python src/eval_60s.py --thick --trials 32

# Watch live in interactive 3D MuJoCo viewer (use mjpython on macOS)
mjpython src/eval_60s.py --view --seed 845245 --trials 1
```

### Reproduce Training & Visualizations

```bash
# GPU-parallel FastTD3 training (requires NVIDIA CUDA GPU + mujoco-warp==3.15.0)
python src/train_fasttd3.py --scene assets/scene.npz --out-dir runs/fasttd3 --num-envs 1024 --total-steps 12000000

# CPU gSDE + CPG PPO baseline
python src/train_ppo_gsde.py --scene assets/scene.npz --out-dir runs/ppo_v4 --num-envs 8 --iters 160

# Regenerate curves, keyframes, and MP4 demos
python src/render_demo.py
```

---

## 6. Repository Structure

```text
pen_spin/
├── README.md
├── requirements.txt
├── assets/
│   ├── scene.npz                    # Compiled Unitree Dex5-S scenes (16mm & 17.6mm) + Stribeck friction
│   ├── fasttd3_spin_demo.mp4        # 15s HD demo video
│   ├── fasttd3_evolution.mp4        # 4-stage RL progression comparison video
│   ├── fasttd3_spin_keyframes.png   # 8-frame high-speed spin strip (0s -> 5s)
│   ├── training_curves.png          # FastTD3 HWM v2 6-panel training diagnostics
│   └── ppo_v4_curves.png            # CPU PPO v4 baseline diagnostics
├── checkpoints/
│   ├── fasttd3_hwm_v2_best.pt       # Best policy (91.4% 60s pass, 72.7 turns, 96.9% thick pen)
│   ├── fasttd3_run1_best.pt         # Intermediate FastTD3 Run 1 checkpoint
│   └── ppo_v4_best.pt               # CPU gSDE+CPG PPO checkpoint
├── logs/                            # JSON training logs for all runs
├── src/
│   ├── train_fasttd3.py             # GPU-parallel FastTD3 + MuJoCo Warp + HWM reward
│   ├── train_ppo_gsde.py            # CPU gSDE + CPG PPO baseline
│   ├── eval_60s.py                  # 60s CPU MuJoCo evaluator (128 seeds + thick pen + 3D viewer)
│   └── render_demo.py               # Offline video & figure generator
└── docs/
    └── report.html                  # Standalone interactive Chinese study report + RL glossary
```

## Acknowledgements

- Hand model and Stribeck friction parameters are from [Unitree Robotics `unitree_dex5s_pen_spin`](https://github.com/unitreerobotics/unitree_dex5s_pen_spin).
- Reward and algorithm design are inspired by **FastTD3** (Seo et al., 2025), **HORA** (Qi et al., CoRL 2022), **Lessons from Learning to Spin "Pens"** (Wang et al., CoRL 2024), and **MuJoCo Warp**.
