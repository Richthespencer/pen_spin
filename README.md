# Dexterous Pen Spinning Without Human Demonstrations

[English](README.md) | [简体中文](README_ZH.md)

**Multi-skill dexterous manipulation for a 22-joint Unitree Dex5-S robotic hand learned entirely through reinforcement learning and reward design — with zero human demonstrations, motion-capture data, or scripted finger trajectories.**

Starting from a flat, motionless palm under randomized free-fall pen drops in MuJoCo, a **single unified neural policy** learns to catch the pen and execute three distinct skills on command within one continuous 12-second sequence: **Horizontal Spin**, **21° Conical Spin**, and **Mid-Air Spinning Toss & Re-Catch**.

![Unified 3-Skill Dexterous Pen Spinning Demo](assets/freestyle_3skill_demo.gif)

- **Full 1280×720 @ 60 FPS Video (with 0.33× slow-motion aerial replay):** [`assets/freestyle_3skill_demo.mp4`](assets/freestyle_3skill_demo.mp4)
- **6-Frame Keyframe Storyboard:** [`assets/freestyle_3skill_keyframes.png`](assets/freestyle_3skill_keyframes.png)
- **Interactive 3D Viewer & Live Control Deck:** Run `mjpython src/interactive_freestyle.py` to switch tricks, adjust playback speed, or test custom pen parameters in real time.
- **Visual Experiment Report (Chinese):** Open [`docs/report.html`](docs/report.html) locally in any browser.

---

## 1. Overview & Key Results

| Capability | Benchmark Protocol (CPU MuJoCo) | Measured Result |
| --- | --- | --- |
| **Unified 3-Skill Combo (12s)** | Single controller (`freestyle_3skill_best.pt`), `0–4s` Horizontal → `4–8s` 21° Cone → `8–12s` Mid-Air Toss | **87.5%** full 12s completion on x86 CPU (`14/16` seeds); showcase `seed 845243`: `4.41` CW turns → `3.65` cone turns (`22.4°`) → `8` clean aerial catches (`19.8 cm`, `102°` mid-air spin) |
| **60-Second Endurance (Standard Pen)** | Horizontal specialist (`fasttd3_hwm_v2_best.pt`), 128 randomized free-fall drops (`16.0 mm` pen) | **91.4%** pass rate (`117/128`, no drop & ≥10 turns), **72.74** passing mean turns (`74.28` max, ~75 RPM) |
| **Unseen Thicker Pen Adaptation** | Same checkpoint evaluated directly on a `17.6 mm` (+10% diameter) pen never seen during training | **96.9%** pass rate (`31/32`), **73.44** passing mean turns (`74.95` max) |

---

## 2. Task & Simulation Setup

The task is evaluated in standard **CPU MuJoCo** using the system-identified **Unitree Dex5-S** right-hand model (fixed wrist, palm facing upward):

| Component | Specification |
| --- | --- |
| **Robotic Hand** | Unitree Dex5-S right hand, 22 actuated finger joints with velocity-dependent joint friction; initialized flat open (`qpos = 0`) at rest |
| **Object** | Rigid cylinder representing a weighted spinning pen: length `230 mm`, diameter `16.0 mm` (plus a `17.6 mm` variant for out-of-distribution testing), mass `35 g` |
| **Initial Condition** | Free-fall drop from rest: center sampled uniformly in `x ∈ [-0.115, -0.085] m`, `y ∈ [-0.015, 0.015] m`, `z ∈ [0.35, 0.65] m`; yaw `∈ [-180°, 180°]`, pitch `∈ [-10°, 10°]` |
| **Physics & Control Rate** | Physics integration at `200 Hz` (`5 ms` step); actuator position targets updated at `50 Hz`, with policy decisions executed at `25 Hz` |
| **Termination & Metric** | Episode terminates if either tip of the pen touches the floor (`z ≤ 0`) or a physics warning occurs. Net turns are computed by integrating the signed horizontal cross-product of the pen axis over every `5 ms` step so back-and-forth oscillation cancels out. |

---

## 3. Reinforcement Learning Philosophy & Reward Design

A core premise of this repository is **zero-demonstration learning**: rather than collecting human motion-capture clips or hand-designing finger gaits, the controller discovers manipulation strategies directly from contact physics and structured reward signals. This allows finger coordination to conform naturally to the mechanical geometry, joint limits, and friction characteristics of the robotic hand.

### 3.1 Observation & Control Interface

- **Closed-loop proprioception and object state (92 dimensions):** At each `25 Hz` control step, the policy receives normalized joint positions and velocities, previous smoothed actuator targets, pen center position and axis orientation, pen linear and angular velocities, distances from all five fingertips to the pen, a 3-way trick command vector, and the current pending aerial score.
- **Residual smoothed position control:** Instead of commanding raw absolute joint angles (which causes high-frequency jitter under contact), the policy outputs bounded offsets around a natural slightly cupped open-palm base posture, passed through an exponential moving average filter before reaching the actuators.

### 3.2 How Reward Structure Drives Emergent Behaviors

In contact-rich manipulation without demonstrations, naive objectives routinely collapse into unintended local optima. Each skill in this project emerged only after aligning the reward function with the underlying physical geometry and failure modes:

#### 1. Horizontal Spin — Monotonic Progress Reward
- **Optimization failure under naive velocity rewards:** Rewarding forward angular velocity more strongly than penalizing reverse velocity creates an exploitable loop: rocking the pen forward and backward by ~60° generates positive net score while achieving zero net rotation. Conversely, overly generous survival rewards induce static clamping.
- **Design solution:** Track the **maximum cumulative clockwise angle** reached so far in each episode and pay reward strictly on **positive increments beyond that running record** (`max(0, current_angle - best_angle_so_far)`), paired with symmetric bounded angular-velocity shaping, modest palm-centering and horizontal-alignment terms, and action smoothness penalties.
- **Observed emergence:** Because backward motion and repeated angles yield zero reward, continuous multi-finger relay is the only high-return solution. Between `4M` and `6M` environment steps across `1,024` parallel GPU hands, the policy undergoes a sharp transition from catching and nudging (~1 turn / 10s) to sustained five-finger rotation (~12 turns / 10s, >72 RPM).

![Emergence of Continuous Pen Spinning](assets/training_curves.png)

#### 2. 21° Conical Spin — Geometry-Constrained Tilt & Curriculum
- **Physical clearance constraint:** With the palm surface at `z ≈ 9.5 cm`, fingertips at `z ≈ 10.7 cm`, and pen half-length at `11.5 cm`, targeting a steep `38°` tilt pushes the lower pen tip down to `z ≈ 5.7 cm`, causing repeated palm collisions that stall rotation.
- **Design solution:** Constrain the target inclination to **`~21°`** (the range that maintains full 360° palm clearance while producing a clearly distinct conical silhouette) and apply a **smooth target-angle curriculum** (`10° → 21°`) while keeping the monotonic rotation progress reward active.

#### 3. Mid-Air Spinning Toss — Deferred Catch Settlement
- **Optimization failure under immediate height rewards:** Paying reward per step for height or zero-contact air time encourages the hand to fling the pen upward and abandon it, collecting high returns prior to episode termination.
- **Design solution:** While the pen is completely airborne (all five fingertips beyond `4.5 cm` and pen height above `15.5 cm`), the environment accumulates a **pending bonus** proportional to apex height and in-flight angular rotation, paying **zero immediate reward**. The accumulated bonus is settled **only upon a clean re-catch** back inside the fingertip envelope; dropping the pen resets the pending bonus to zero.
- **Observed emergence:** Coupling launch and recovery through deferred settlement causes the policy to discover an upward flick with angular momentum, a brief open-palm receiving posture, and damped re-catching — reaching up to `8` clean catches in `4 seconds` (`~20 cm` apex, `100°+` mid-air rotation; up to `23 cm` / `140°` for the dedicated specialist).

#### 4. Training Efficiency & Stability
- **GPU-parallel physics simulation:** Using **MuJoCo Warp**, `1,024` independent environments execute in parallel on a single Tesla T4 GPU (`~44k` `50 Hz` steps/s, ~70× faster than CPU), supplying tens of millions of contact interactions within under an hour.
- **Off-policy learning with distributional value estimation:** Rather than discarding experience after every update, transitions are stored in a large GPU replay buffer and sampled in large batches (`4,096`). Predicting a probability distribution over future returns (instead of a single scalar average) with twin value networks significantly reduces value overestimation and variance during unpredictable high-speed contact events.

---

## 4. Multi-Skill Architecture & Unification Pipeline

Training a single policy to discover all three skills simultaneously from scratch suffers from severe gradient interference: the fast-converging horizontal spin dominates value updates and suppresses exploration of conical tilt and aerial release. We address this with a two-stage pipeline:

1. **Stage 1 — Dedicated Skill Specialists:** Train three single-skill policies independently on `1,024` parallel GPU environments (`src/train_fasttd3.py`, `src/train_specialist.py`, `src/train_aerial360.py`), allowing each reward landscape to converge cleanly without cross-skill interference.
2. **Stage 2 — Unified Command-Conditioned Policy (`src/train_freestyle_3skill.py`):** Train one 92-dimensional neural controller equipped with a dedicated skill-conditioning residual adapter. During 12-second rollouts that switch commands mid-spin (`Horizontal → Cone → Mid-Air Toss`), the unified actor combines:
   - **Online multi-teacher action alignment:** Querying the corresponding specialist on the unified policy's own visited states to transfer each gait cleanly.
   - **Direct RL optimization against physics rewards:** Refining transition stability, finger handoffs, and recovery across skill boundaries as the imitation weight decays over training.

![Unified 3-Skill Training Progress](assets/freestyle_3skill_curves.png)

> **Scope note on skill selection:** Three independent training runs (~20M steps) were also conducted for continuous *counter-clockwise* spinning on the same fixed-wrist, palm-up right hand. Due to right-hand thumb opposition without wrist rotation, reverse motion consistently converged to a slower 2–3 finger pinching gait (~25–30 RPM) rather than fluid five-finger rolling. Focusing the unified controller on three biomechanically compatible, visually distinct tricks raised 12-second uninterrupted combo reliability to **87.5%** (`14/16` seeds on x86 CPU).

---

## 5. Evaluation Results

All benchmarks below run strictly in **CPU MuJoCo** from randomized free-fall drops without resetting between skills.

### 5.1 Unified 3-Skill 12-Second Continuous Combo (`checkpoints/freestyle_3skill_best.pt`)

Sequence: `0–4s` Horizontal Spin → `4–8s` 21° Conical Spin → `8–12s` Mid-Air Spinning Toss.

| Evaluation Platform | Horizontal Spin (0–4s) | 21° Conical Spin (4–8s) | Mid-Air Spinning Toss (8–12s) | Full 12s Completion |
| --- | ---: | ---: | ---: | ---: |
| **16-Seed Mean (x86 CPU)** | **4.48 turns** | **3.75 turns @ 20.1°** | **5.88 catches** (`20.0 cm`, `82.6°` air spin) | **87.5% (14 / 16)** |
| **16-Seed Mean (Apple Silicon CPU)** | **4.47 turns** | **3.44 turns @ 21.3°** | **3.19 catches** (max `8`, `107°` air spin) | **50.0% (8 / 16)** |
| **Showcase Rollout (`seed 845243`)** | **4.41 turns** | **3.65 turns @ 22.4°** | **8 catches** (`19.8 cm`, `102°` air spin) | **12.00s PASS** |

*(Differences between x86 and ARM CPUs stem from minor floating-point rounding divergence during sensitive high-speed mid-air re-catch contacts using the identical checkpoint.)*

### 5.2 60-Second Endurance & Pen-Diameter Generalization (`checkpoints/fasttd3_hwm_v2_best.pt`)

| Benchmark | Seeds | 60s Pass Rate (No Drop & ≥10 Turns) | Overall Mean Turns | Passing Mean Turns | Max Turns (60s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Standard Pen (`16.0 mm`)** | `845230–845245` (16 seeds) | **93.8% (15 / 16)** | 70.21 | 72.83 | 74.12 |
| **Standard Pen (`16.0 mm`)** | `845230–845357` (128 seeds) | **91.4% (117 / 128)** | 67.91 | **72.74** | **74.28** |
| **Unseen Thicker Pen (`17.6 mm`, +10%)** | `845230–845261` (32 seeds) | **96.9% (31 / 32)** | 72.34 | **73.44** | **74.95** |

---

## 6. Quick Start

### Installation

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Interactive 3D Viewer & Web Control Deck

Launches the native MuJoCo 3D viewer paired with a live browser control panel (`http://127.0.0.1:8765`). Use keys `1` / `2` / `3` to trigger individual tricks, `4` for automatic 12-second combos, `-` / `=` for slow-motion playback, or adjust pen mass, diameter, and gravity live:

```bash
# macOS (mjpython is required for MuJoCo's passive 3D window)
mjpython src/interactive_freestyle.py --seed 845243

# Linux
python src/interactive_freestyle.py --seed 845243
```

### Evaluation & Visualization

```bash
# Render 1280x720 @ 60fps demo video and 6-frame keyframe poster
python src/render_freestyle_3skill.py --seed 845243 --fps 60 --width 1280 --height 720

# Run 60-second endurance benchmark across 128 standard drops
python src/eval_60s.py --trials 128

# Evaluate zero-retraining adaptation on the 17.6mm thicker pen
python src/eval_60s.py --thick --trials 32

# Regenerate training and emergence figures
python src/plot_curves.py
```

### Training From Scratch (NVIDIA CUDA GPU + `mujoco-warp`)

```bash
# 1. Horizontal Spin specialist
python src/train_fasttd3.py --scene assets/scene.npz --out-dir runs/cw --num-envs 1024 --total-steps 12000000

# 2. 21° Conical Spin specialist
python src/train_specialist.py --scene assets/scene.npz --skill cone --resume checkpoints/fasttd3_hwm_v2_best.pt --out-dir runs/cone --num-envs 1024

# 3. Mid-Air Spinning Toss specialist
python src/train_aerial360.py --scene assets/scene.npz --resume checkpoints/fasttd3_hwm_v2_best.pt --out-dir runs/aerial --num-envs 1024

# 4. Unify all 3 specialists into one command-conditioned controller
python src/train_freestyle_3skill.py --scene assets/scene.npz --out-dir runs/freestyle_3skill --num-envs 1024 --amp
```

---

## 7. Repository Structure

```text
pen_spin/
├── README.md                              # English documentation
├── README_ZH.md                           # Simplified Chinese documentation
├── requirements.txt
├── assets/
│   ├── scene.npz                          # Compiled Unitree Dex5-S scenes (16.0mm & 17.6mm pens)
│   ├── freestyle_3skill_demo.gif          # Animated 3-skill combo GIF (13.3s, 680x383 @ 15fps)
│   ├── freestyle_3skill_demo.mp4          # 1280x720 @ 60fps 3-skill combo demo + 0.33x slow-mo
│   ├── freestyle_3skill_keyframes.png     # 6-frame 3-skill keyframe storyboard
│   ├── freestyle_3skill_curves.png        # Unified 3-skill training curves
│   ├── training_curves.png                # Horizontal spin emergence curves
│   ├── fasttd3_spin_demo.mp4              # 15s single-skill horizontal spin demo
│   └── fasttd3_evolution.mp4              # 4-stage learning progression comparison
├── checkpoints/
│   ├── freestyle_3skill_best.pt           # Final unified 3-skill single-network controller
│   ├── fasttd3_hwm_v2_best.pt             # Horizontal Spin specialist
│   ├── specialist_cone_best.pt            # 21° Conical Spin specialist
│   └── specialist_aerial360_best.pt       # Mid-Air Spinning Toss specialist
├── logs/                                  # JSON training and evaluation logs
├── src/
│   ├── interactive_freestyle.py           # Live 3D MuJoCo viewer + web control deck
│   ├── render_freestyle_3skill.py         # 60fps video & storyboard renderer
│   ├── plot_curves.py                     # Training & emergence figure generator
│   ├── eval_60s.py                        # 60-second CPU benchmark evaluator
│   ├── train_fasttd3.py                   # GPU-parallel Horizontal Spin training
│   ├── train_specialist.py                # GPU-parallel Conical Spin specialist training
│   ├── train_aerial360.py                 # GPU-parallel Mid-Air Spinning Toss training
│   ├── train_freestyle_3skill.py          # Unified 3-skill merging & RL fine-tuning
│   └── train_freestyle.py                 # Shared network modules & geometry helpers
└── docs/
    └── report.html                        # Standalone visual report (Chinese)
```

## Acknowledgements

- The Unitree Dex5-S robotic hand physics model and calibrated joint friction parameters originate from [Unitree Robotics `unitree_dex5s_pen_spin`](https://github.com/unitreerobotics/unitree_dex5s_pen_spin).
- Training and physics workflows build on **MuJoCo**, **MuJoCo Warp**, and algorithmic ideas from **FastTD3**, **HORA**, and **Lessons from Learning to Spin "Pens"**.
