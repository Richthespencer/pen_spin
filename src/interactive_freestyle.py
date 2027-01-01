"""Interactive 3D MuJoCo 3-Skill Freestyle Studio (Native 3D Viewer + Live Web Control Deck).

Launch with `mjpython` on macOS:
    mjpython src/interactive_freestyle.py

Controls our Elite Unified 3-Skill Single-Network Policy (freestyle_3skill_best.pt):
  1 : High-Speed CW Horizontal Spin (~75 RPM)
  2 : 21° Tilted Cone Charge Spin (~3.8 turns / 4s)
  3 : Aerial Spin Toss & Catch (5-8 zero-contact catches / 4s, up to 23cm / 100°+ air spin!)
  4 : Auto 3-Skill Seamless Freestyle Combo (cycles 1 -> 2 -> 3 every 4.0s)
"""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time
import webbrowser

import mujoco
import mujoco.viewer
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from train_freestyle import (  # noqa: E402
    ACT_DIM,
    ACTION_REPEAT,
    BASE_OBS_DIM,
    FINGERTIP_BODIES,
    RL_DT,
    EmpiricalNorm as FreestyleObsNorm,
    FreestyleActor as LegacyFreestyle4Actor,
    shaft_np,
)
from train_freestyle_3skill import (  # noqa: E402
    NUM_SKILLS,
    OBS_DIM,
    Freestyle3Actor,
)
from train_specialist import Actor as SpecialistActor, EmpiricalNorm as SpecialistObsNorm  # noqa: E402

SKILL_LABELS = ["1. CW Spin", "2. 21° Tilted Cone", "3. Aerial Spin Toss"]


class PolicySuite3:
    """Holds the Unified 92-dim 3-Skill Policy AND the 3 Pure-RL Specialist Teachers."""

    def __init__(self, ckpt_dir: Path):
        self.has_specialists = False
        ck_u = torch.load(ckpt_dir / "freestyle_3skill_best.pt", map_location="cpu", weights_only=False)
        self.unified_actor = Freestyle3Actor(OBS_DIM, ACT_DIM)
        self.unified_actor.load_state_dict(ck_u["actor"])
        self.unified_actor.eval()
        self.unified_norm = FreestyleObsNorm(BASE_OBS_DIM)
        self.unified_norm.load_state_dict(ck_u["obs_norm"])
        self.unified_norm.eval()

        p_cw = ckpt_dir / "fasttd3_hwm_v2_best.pt"
        p_cone = ckpt_dir / "specialist_cone_best.pt"
        p_air = ckpt_dir / "specialist_aerial360_best.pt"
        self.spec_actors = []
        self.spec_norms = []
        self.air_actor = self.air_norm = None
        if p_cw.exists() and p_cone.exists() and p_air.exists():
            for p in (p_cw, p_cone):
                ck = torch.load(p, map_location="cpu", weights_only=False)
                a = SpecialistActor(BASE_OBS_DIM, ACT_DIM)
                a.load_state_dict(ck["actor"])
                a.eval()
                n = SpecialistObsNorm(BASE_OBS_DIM)
                n.load_state_dict(ck["obs_norm"])
                n.eval()
                self.spec_actors.append(a)
                self.spec_norms.append(n)
            ck_a = torch.load(p_air, map_location="cpu", weights_only=False)
            self.air_actor = LegacyFreestyle4Actor(BASE_OBS_DIM + 5, ACT_DIM)
            self.air_actor.load_state_dict(ck_a["actor"])
            self.air_actor.eval()
            self.air_norm = FreestyleObsNorm(BASE_OBS_DIM)
            self.air_norm.load_state_dict(ck_a["obs_norm"])
            self.air_norm.eval()
            self.has_specialists = True

    @torch.no_grad()
    def act(self, obs_92: np.ndarray, skill_id: int, mode: str) -> np.ndarray:
        if mode == "specialist" and self.has_specialists:
            if skill_id < 2:
                x88 = torch.from_numpy(obs_92[:BASE_OBS_DIM]).unsqueeze(0)
                return self.spec_actors[skill_id](self.spec_norms[skill_id](x88)).squeeze(0).numpy()
            obs_93 = np.concatenate([obs_92[:BASE_OBS_DIM], np.array([0.0, 0.0, 0.0, 1.0, obs_92[-1]], dtype=np.float32)])
            x93 = torch.from_numpy(obs_93).unsqueeze(0)
            return self.air_actor(self.air_norm(x93)).squeeze(0).numpy()
        x92 = torch.from_numpy(obs_92).unsqueeze(0)
        return self.unified_actor(self.unified_norm(x92)).squeeze(0).numpy()


HTML_UI = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Dex5-S MuJoCo 灵巧手三招花式转笔控制台</title>
<style>
  :root {
    --bg: #0c111a; --card: #141c28; --border: #253247; --text: #edf2f9; --muted: #93a6be;
    --c0: #48efdd; --c1: #c77dff; --c2: #6ede8a; --c3: #4ea8de; --danger: #ff6b6b;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", sans-serif; padding: 14px; font-size: 13px; }
  .wrap { max-width: 540px; margin: 0 auto; display: flex; flex-direction: column; gap: 12px; }
  .header { display: flex; justify-content: space-between; align-items: center; padding: 10px 14px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; }
  .title { font-size: 15px; font-weight: 700; }
  .badge { font-size: 11px; padding: 3px 8px; border-radius: 999px; background: #1e2a3b; color: var(--c0); font-weight: 600; }
  .badge.air { background: rgba(110,222,138,0.22); color: var(--c2); }
  .badge.drop { background: rgba(255,107,107,0.22); color: var(--danger); }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px 14px; }
  .card h3 { font-size: 12px; text-transform: uppercase; letter-spacing: 0.6px; color: var(--muted); margin-bottom: 10px; display: flex; justify-content: space-between; align-items: center; }
  .skill-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; }
  .btn { border: 1px solid var(--border); background: #1a2434; color: var(--text); border-radius: 9px; padding: 9px 10px; font-size: 12.5px; font-weight: 600; cursor: pointer; transition: all 0.12s; text-align: left; }
  .btn:hover { background: #233147; transform: translateY(-1px); }
  .btn.active-0 { border-color: var(--c0); background: rgba(72,239,221,0.16); color: var(--c0); }
  .btn.active-1 { border-color: var(--c1); background: rgba(199,125,255,0.16); color: var(--c1); }
  .btn.active-2 { border-color: var(--c2); background: rgba(110,222,138,0.16); color: var(--c2); }
  .btn.active-auto { border-color: var(--c3); background: rgba(78,168,222,0.18); color: var(--c3); }
  .btn-sub { display: block; font-size: 10.5px; font-weight: 400; color: var(--muted); margin-top: 2px; }
  .row { display: flex; gap: 8px; flex-wrap: wrap; }
  .row .btn { flex: 1; text-align: center; padding: 8px 8px; font-size: 12px; }
  .slider-row { display: grid; grid-template-columns: 128px 1fr 56px; align-items: center; gap: 10px; margin-bottom: 8px; }
  .slider-row:last-child { margin-bottom: 0; }
  .slider-row label { color: var(--muted); font-size: 12px; }
  .slider-row input[type=range] { width: 100%; accent-color: var(--c0); cursor: pointer; }
  .slider-row .val { text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; font-size: 12px; color: var(--text); }
  .metrics { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
  .m-box { background: #101722; border: 1px solid #1e2a3b; border-radius: 8px; padding: 8px 6px; text-align: center; }
  .m-k { font-size: 10px; color: var(--muted); }
  .m-v { font-size: 15px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .fingers { display: grid; grid-template-columns: repeat(5, 1fr); gap: 6px; margin-top: 10px; }
  .f-pill { text-align: center; padding: 5px 4px; border-radius: 7px; background: #101722; border: 1px solid #1f2b3d; font-size: 11px; color: var(--muted); transition: all 0.08s; }
  .f-pill.on { background: rgba(72,239,221,0.22); border-color: var(--c0); color: var(--c0); font-weight: 700; }
  .toggle-row { display: flex; gap: 8px; margin-top: 8px; align-items: center; justify-content: space-between; font-size: 12px; color: var(--muted); }
  .seg { display: inline-flex; background: #101722; border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  .seg button { background: none; border: none; color: var(--muted); padding: 5px 10px; font-size: 11.5px; font-weight: 600; cursor: pointer; }
  .seg button.on { background: var(--c3); color: #09101a; }
  .hint { font-size: 11px; color: var(--muted); line-height: 1.5; }
  code { background: #1b2535; padding: 1px 5px; border-radius: 4px; color: var(--c0); font-size: 11px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <div class="title">Dex5-S 精品三招花式转笔控制台</div>
      <div style="font-size:11px;color:var(--muted);margin-top:2px;">单网络 92 维纯 RL · 12s 三招连招过关率 88%</div>
    </div>
    <span id="status-badge" class="badge">RUNNING</span>
  </div>

  <div class="card">
    <h3>
      <span>三招实时无缝切招</span>
      <span id="active-skill-label" style="color:var(--c0);font-weight:700;">—</span>
    </h3>
    <div class="skill-grid">
      <button id="sk-0" class="btn" onclick="setSkill(0)">1. 高速顺转<span class="btn-sub">~75 RPM 平转</span></button>
      <button id="sk-1" class="btn" onclick="setSkill(1)">2. 21° 立锥转<span class="btn-sub">四指斜扫连转</span></button>
      <button id="sk-2" class="btn" onclick="setSkill(2)">3. 空中转体连抛<span class="btn-sub">零接触抛接杂耍</span></button>
    </div>
    <div class="row" style="margin-top:8px;">
      <button id="sk-auto" class="btn" onclick="toggleAuto()">4. 自动三招连演（每 4s 无缝切换）</button>
    </div>
    <div class="toggle-row">
      <span>策略模式</span>
      <div class="seg">
        <button id="pm-unified" onclick="setParam('policy_mode','unified')">单网络三招合体</button>
        <button id="pm-specialist" onclick="setParam('policy_mode','specialist')">单招专精教师</button>
      </div>
    </div>
  </div>

  <div class="card">
    <h3><span>场景与干扰操作</span><span id="seed-lbl" style="color:var(--muted);font-weight:400;">seed —</span></h3>
    <div class="row">
      <button class="btn" onclick="cmd('reset_random')">随机高空落笔 (R)</button>
      <button class="btn" onclick="cmd('reset_showcase')">示范局 (O)</button>
      <button class="btn" onclick="cmd('reset_inhand')">手中起手 (T)</button>
    </div>
    <div class="row" style="margin-top:8px;">
      <button class="btn" onclick="cmd('perturb')">外力戳笔干扰 (P)</button>
      <button id="btn-pause" class="btn" onclick="cmd('toggle_pause')">暂停 / 继续 (Space)</button>
      <button id="btn-respawn" class="btn" onclick="cmd('toggle_respawn')">掉笔自动重投: 开</button>
    </div>
  </div>

  <div class="card">
    <h3><span>物理与控制参数（实时生效）</span><button class="btn" style="padding:3px 8px;font-size:11px;" onclick="cmd('reset_params')">恢复默认</button></h3>
    <div class="slider-row">
      <label>播放倍速 (慢动作)</label>
      <input id="sl-speed" type="range" min="0.15" max="2.00" step="0.05" oninput="sliderSet('sim_speed', this.value)" />
      <span id="v-sim_speed" class="val">1.00x</span>
    </div>
    <div class="slider-row">
      <label>动作幅度 Scale</label>
      <input id="sl-scale" type="range" min="0.40" max="1.20" step="0.02" oninput="sliderSet('action_scale', this.value)" />
      <span id="v-action_scale" class="val">0.95</span>
    </div>
    <div class="slider-row">
      <label>动作平滑 EMA</label>
      <input id="sl-ema" type="range" min="0.00" max="0.75" step="0.02" oninput="sliderSet('ema', this.value)" />
      <span id="v-ema" class="val">0.30</span>
    </div>
    <div class="slider-row">
      <label>笔重 Mass (g)</label>
      <input id="sl-mass" type="range" min="15" max="70" step="1" oninput="sliderSet('pen_mass_g', this.value)" />
      <span id="v-pen_mass_g" class="val">35g</span>
    </div>
    <div class="slider-row">
      <label>笔粗细 Diameter</label>
      <input id="sl-diam" type="range" min="12.0" max="22.0" step="0.4" oninput="sliderSet('pen_diam_mm', this.value)" />
      <span id="v-pen_diam_mm" class="val">16.0mm</span>
    </div>
    <div class="slider-row">
      <label>重力倍率 Gravity</label>
      <input id="sl-grav" type="range" min="0.30" max="1.50" step="0.05" oninput="sliderSet('gravity_scale', this.value)" />
      <span id="v-gravity_scale" class="val">1.00g</span>
    </div>
    <div class="slider-row">
      <label>关节摩擦 Friction</label>
      <input id="sl-fric" type="range" min="0.30" max="2.00" step="0.05" oninput="sliderSet('friction_scale', this.value)" />
      <span id="v-friction_scale" class="val">1.00x</span>
    </div>
    <div class="slider-row">
      <label>电机噪声 Noise</label>
      <input id="sl-noise" type="range" min="0.00" max="0.25" step="0.01" oninput="sliderSet('action_noise', this.value)" />
      <span id="v-action_noise" class="val">0.00</span>
    </div>
  </div>

  <div class="card">
    <h3><span>实时遥测与五指接触监控</span><span id="t-alive" style="color:var(--muted);font-weight:400;">0.0s</span></h3>
    <div class="metrics">
      <div class="m-box"><div class="m-k">当前招式圈数</div><div id="m-turns" class="m-v" style="color:var(--c0);">0.00</div></div>
      <div class="m-box"><div class="m-k">瞬时转速 RPM</div><div id="m-rpm" class="m-v" style="color:#ff9f1c;">0</div></div>
      <div class="m-box"><div class="m-k">倾角 Tilt</div><div id="m-tilt" class="m-v" style="color:var(--c1);">0.0°</div></div>
      <div class="m-box"><div class="m-k">高度 / 抛接</div><div id="m-air" class="m-v" style="color:var(--c2);">0cm / 0</div></div>
    </div>
    <div class="fingers">
      <div id="f-thumb" class="f-pill">拇指</div>
      <div id="f-index" class="f-pill">食指</div>
      <div id="f-middle" class="f-pill">中指</div>
      <div id="f-ring" class="f-pill">无名指</div>
      <div id="f-little" class="f-pill">小指</div>
    </div>
  </div>

  <div class="card hint">
    <strong>快捷键（3D 窗口内）：</strong><code>1/2/3</code> 切招 · <code>4</code> 自动三招连演 · <code>M</code> 切合体/专精 · <code>- / =</code> 调倍速 · <code>R</code> 随机重投 · <code>P</code> 戳笔干扰 · <code>Space</code> 暂停；<strong>双击笔 + Ctrl 拖拽</strong>可亲手在 3D 里拨动这支笔！
  </div>
</div>

<script>
let dragging = false;
document.querySelectorAll('input[type=range]').forEach(el => {
  el.addEventListener('pointerdown', () => dragging = true);
  el.addEventListener('pointerup', () => dragging = false);
});
async function post(payload) {
  await fetch('/api/update', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) });
  poll();
}
function setSkill(sk) { post({ auto_combo: false, skill_id: sk }); }
function toggleAuto() { post({ cmd: 'toggle_auto' }); }
function setParam(k, v) { const o = {}; o[k] = v; post(o); }
function sliderSet(k, v) {
  const num = parseFloat(v);
  const el = document.getElementById('v-' + k);
  if (el) el.textContent = fmt(k, num);
  post({ [k]: num });
}
function cmd(name) { post({ cmd: name }); }
function fmt(k, v) {
  if (k === 'sim_speed') return v.toFixed(2) + 'x';
  if (k === 'pen_mass_g') return Math.round(v) + 'g';
  if (k === 'pen_diam_mm') return v.toFixed(1) + 'mm';
  if (k === 'gravity_scale') return v.toFixed(2) + 'g';
  if (k === 'friction_scale') return v.toFixed(2) + 'x';
  return v.toFixed(2);
}
async function poll() {
  try {
    const r = await fetch('/api/state');
    const s = await r.json();
    for (let i = 0; i < 3; i++) {
      document.getElementById('sk-' + i).className = 'btn' + (s.skill_id === i ? (' active-' + i) : '');
    }
    document.getElementById('sk-auto').className = 'btn' + (s.auto_combo ? ' active-auto' : '');
    document.getElementById('active-skill-label').textContent = s.skill_name + (s.auto_combo ? ' (自动连演)' : '');
    document.getElementById('pm-unified').className = s.policy_mode === 'unified' ? 'on' : '';
    document.getElementById('pm-specialist').className = s.policy_mode === 'specialist' ? 'on' : '';
    document.getElementById('pm-specialist').disabled = !s.has_specialists;
    document.getElementById('seed-lbl').textContent = 'seed ' + s.seed;
    document.getElementById('t-alive').textContent = s.t_alive.toFixed(1) + 's';
    document.getElementById('btn-pause').textContent = s.paused ? '继续 (Space)' : '暂停 (Space)';
    document.getElementById('btn-respawn').textContent = '掉笔自动重投: ' + (s.auto_respawn ? '开' : '关');

    const badge = document.getElementById('status-badge');
    if (s.dropped) { badge.textContent = 'DROPPED'; badge.className = 'badge drop'; }
    else if (s.paused) { badge.textContent = 'PAUSED'; badge.className = 'badge'; }
    else if (s.is_airborne) { badge.textContent = 'AIRBORNE!'; badge.className = 'badge air'; }
    else { badge.textContent = s.sim_speed.toFixed(2) + 'x LIVE'; badge.className = 'badge'; }

    document.getElementById('m-turns').textContent = (s.seg_turns >= 0 ? '+' : '') + s.seg_turns.toFixed(2);
    document.getElementById('m-rpm').textContent = Math.round(s.rpm);
    document.getElementById('m-tilt').textContent = s.tilt_deg.toFixed(1) + '°';
    document.getElementById('m-air').textContent = s.z_cm.toFixed(1) + 'cm / ' + s.aerial_catches;

    ['thumb','index','middle','ring','little'].forEach(f => {
      document.getElementById('f-' + f).className = 'f-pill' + (s.contacts[f] ? ' on' : '');
    });

    if (!dragging) {
      const map = {
        sim_speed: 'sl-speed', action_scale: 'sl-scale', ema: 'sl-ema',
        pen_mass_g: 'sl-mass', pen_diam_mm: 'sl-diam', gravity_scale: 'sl-grav',
        friction_scale: 'sl-fric', action_noise: 'sl-noise'
      };
      for (const [k, id] of Object.entries(map)) {
        document.getElementById(id).value = s[k];
        document.getElementById('v-' + k).textContent = fmt(k, s[k]);
      }
    }
  } catch (e) {}
}
setInterval(poll, 120);
poll();
</script>
</body>
</html>
"""


def start_web_server(state: dict, lock: threading.Lock, port: int):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            if self.path == "/" or self.path.startswith("/?"):
                body = HTML_UI.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                with lock:
                    snap = json.dumps(state).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(snap)))
                self.end_headers()
                self.wfile.write(snap)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self.path != "/api/update":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                msg = json.loads(raw.decode("utf-8"))
            except Exception:
                msg = {}
            with lock:
                for k in ("sim_speed", "action_scale", "ema", "pen_mass_g", "pen_diam_mm", "gravity_scale", "friction_scale", "action_noise"):
                    if k in msg:
                        state[k] = float(msg[k])
                if "auto_combo" in msg:
                    state["auto_combo"] = bool(msg["auto_combo"])
                if "skill_id" in msg:
                    new_sk = int(msg["skill_id"]) % NUM_SKILLS
                    if new_sk != state["skill_id"]:
                        state["skill_id"] = new_sk
                        state["seg_signed"] = 0.0
                        state["seg_start_t"] = state["t_alive"]
                if "policy_mode" in msg and msg["policy_mode"] in ("unified", "specialist"):
                    state["policy_mode"] = msg["policy_mode"]
                c = msg.get("cmd")
                if c == "toggle_auto":
                    state["auto_combo"] = not state["auto_combo"]
                    state["seg_start_t"] = state["t_alive"]
                elif c == "toggle_pause":
                    state["paused"] = not state["paused"]
                elif c == "toggle_respawn":
                    state["auto_respawn"] = not state["auto_respawn"]
                elif c in ("reset_random", "reset_showcase", "reset_inhand", "perturb"):
                    state["pending_cmd"] = c
                elif c == "reset_params":
                    state.update({
                        "sim_speed": 1.0,
                        "action_scale": 0.95,
                        "ema": 0.30,
                        "pen_mass_g": 35.0,
                        "pen_diam_mm": 16.0,
                        "gravity_scale": 1.0,
                        "friction_scale": 1.0,
                        "action_noise": 0.0,
                    })
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=845243)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args()

    with np.load(ROOT / "assets" / "scene.npz") as s:
        m = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": s["mjb"].tobytes()})
        static, dynamic, speed = s["static"].copy(), s["dynamic"].copy(), float(s["speed"])
    # Apply clean studio two-tone hand & bright glare-free floor styling (zero physics change)
    m.vis.headlight.active = 1
    m.vis.headlight.ambient[:] = [0.36, 0.37, 0.40]
    m.vis.headlight.diffuse[:] = [0.62, 0.63, 0.66]
    m.vis.headlight.specular[:] = [0.34, 0.36, 0.40]
    m.geom_rgba[0] = [0.84, 0.87, 0.91, 1.0]
    for g in range(1, m.ngeom - 1):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if "silicone" in nm:
            m.geom_rgba[g] = [0.21, 0.25, 0.32, 1.0]
        elif "palm" in nm or "imu" in nm:
            m.geom_rgba[g] = [0.76, 0.80, 0.85, 1.0]
        else:
            m.geom_rgba[g] = [0.92, 0.94, 0.97, 1.0]
    m.geom_rgba[m.ngeom - 1] = [0.96, 0.38, 0.22, 1.0]  # high-contrast coral-orange pen
    diff = static - dynamic
    d = mujoco.MjData(m)
    (pen_geom,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    pen_body = m.nbody - 1
    base_pen_mass = float(m.body_mass[pen_body])
    base_pen_inertia = m.body_inertia[pen_body].copy()
    pen_half = float(m.geom_size[pen_geom, 1])

    act_low = m.jnt_range[:22, 0].astype(np.float32)
    act_high = m.jnt_range[:22, 1].astype(np.float32)
    q_base = (0.48 * 0.5 * (act_low + act_high)).astype(np.float32)
    cradle = np.array([-0.10, 0.0, 0.130], dtype=np.float32)

    def body_to_finger(bid):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        for fn in ("thumb", "index", "middle", "ring", "little"):
            if fn in name:
                return fn
        return None

    geom_finger = {g: body_to_finger(int(m.geom_bodyid[g])) for g in range(m.ngeom)}

    suite = PolicySuite3(ROOT / "checkpoints")
    print(f"Loaded Unified 3-Skill Freestyle Policy (specialists available: {suite.has_specialists})", flush=True)

    lock = threading.Lock()
    state = {
        "skill_id": 0,
        "skill_name": SKILL_LABELS[0],
        "auto_combo": True,
        "policy_mode": "unified",
        "has_specialists": suite.has_specialists,
        "paused": False,
        "auto_respawn": True,
        "seed": args.seed,
        "sim_speed": 1.0,
        "action_scale": 0.95,
        "ema": 0.30,
        "pen_mass_g": 35.0,
        "pen_diam_mm": 16.0,
        "gravity_scale": 1.0,
        "friction_scale": 1.0,
        "action_noise": 0.0,
        "t_alive": 0.0,
        "seg_start_t": 0.0,
        "seg_signed": 0.0,
        "seg_turns": 0.0,
        "rpm": 0.0,
        "tilt_deg": 0.0,
        "z_cm": 0.0,
        "aerial_catches": 0,
        "is_airborne": False,
        "dropped": False,
        "contacts": {f: False for f in ("thumb", "index", "middle", "ring", "little")},
        "pending_cmd": None,
    }

    rng_ctrl = np.random.default_rng()
    q_target = q_base.copy()
    prev_xy = complex(1.0, 0.0)
    air_pending = 0.0
    air_steps = 0
    drop_time = None

    def reset_env(seed: int, in_hand: bool = False):
        nonlocal q_target, prev_xy, air_pending, air_steps, drop_time
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(m, d)
        m.dof_frictionloss[:22] = static * state["friction_scale"]
        if in_hand:
            d.qpos[:22] = q_base
            d.qpos[22:25] = [-0.10, 0.0, 0.142]
            yaw, pitch = rng.uniform(-180.0, 180.0), rng.uniform(-4.0, 4.0)
        else:
            d.qpos[:22] = 0.0
            d.qpos[22:25] = rng.uniform([-0.115, -0.015, 0.35], [-0.085, 0.015, 0.65])
            yaw, pitch = rng.uniform([-180.0, -10.0], [180.0, 10.0])
        a_ang, b_ang = np.deg2rad([yaw, -pitch]) * 0.5
        u, v_s, cx, cz = np.cos(a_ang), np.sin(a_ang), np.cos(b_ang), np.sin(b_ang)
        d.qpos[25:] = [u * cx, -v_s * cz, u * cz, v_s * cx]
        mujoco.mj_forward(m, d)
        q_target = q_base.copy()
        d.ctrl[::2] = q_target
        ax0 = shaft_np(d.qpos[25:])
        prev_xy = complex(float(ax0[0]), float(ax0[1]))
        air_pending = 0.0
        air_steps = 0
        drop_time = None
        state["seed"] = seed
        state["t_alive"] = 0.0
        state["seg_start_t"] = 0.0
        state["seg_signed"] = 0.0
        state["seg_turns"] = 0.0
        state["aerial_catches"] = 0
        state["is_airborne"] = False
        state["dropped"] = False
        if state["auto_combo"]:
            state["skill_id"] = 0
            state["skill_name"] = SKILL_LABELS[0]

    reset_env(args.seed, in_hand=False)

    def key_callback(keycode: int):
        with lock:
            if keycode in (ord("1"), ord("2"), ord("3")):
                sk = keycode - ord("1")
                state["auto_combo"] = False
                if sk != state["skill_id"]:
                    state["skill_id"] = sk
                    state["skill_name"] = SKILL_LABELS[sk]
                    state["seg_signed"] = 0.0
                    state["seg_start_t"] = state["t_alive"]
            elif keycode == ord("4"):
                state["auto_combo"] = not state["auto_combo"]
                state["seg_start_t"] = state["t_alive"]
            elif keycode in (ord("M"), ord("m")):
                if state["has_specialists"]:
                    state["policy_mode"] = "specialist" if state["policy_mode"] == "unified" else "unified"
            elif keycode == ord("-"):
                state["sim_speed"] = max(0.15, round(state["sim_speed"] - 0.15, 2))
            elif keycode in (ord("="), ord("+")):
                state["sim_speed"] = min(2.00, round(state["sim_speed"] + 0.15, 2))
            elif keycode in (ord("R"), ord("r")):
                state["pending_cmd"] = "reset_random"
            elif keycode in (ord("O"), ord("o")):
                state["pending_cmd"] = "reset_showcase"
            elif keycode in (ord("T"), ord("t")):
                state["pending_cmd"] = "reset_inhand"
            elif keycode in (ord("P"), ord("p")):
                state["pending_cmd"] = "perturb"
            elif keycode == 32:
                state["paused"] = not state["paused"]

    server = start_web_server(state, lock, args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"Control Deck live at {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    with mujoco.viewer.launch_passive(m, d, key_callback=key_callback) as viewer:
        viewer.scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        viewer.cam.lookat[:] = [-0.075, 0.0, 0.195]
        viewer.cam.distance = 0.60
        viewer.cam.azimuth = 27.0
        viewer.cam.elevation = -37.0

        while viewer.is_running():
            with lock:
                pending = state["pending_cmd"]
                state["pending_cmd"] = None
                if pending == "reset_random":
                    reset_env(int(rng_ctrl.integers(100000, 999999)), in_hand=False)
                elif pending == "reset_showcase":
                    reset_env(args.seed, in_hand=False)
                elif pending == "reset_inhand":
                    reset_env(int(rng_ctrl.integers(100000, 999999)), in_hand=True)
                elif pending == "perturb":
                    d.qvel[22:25] += rng_ctrl.uniform([-0.25, -0.25, 0.15], [0.25, 0.25, 0.45])
                    d.qvel[25:28] += rng_ctrl.uniform(-3.0, 3.0, size=3)

                paused = state["paused"]
                sim_speed = state["sim_speed"]
                act_scale = state["action_scale"]
                ema = state["ema"]
                mass_ratio = state["pen_mass_g"] / 35.0
                m.body_mass[pen_body] = base_pen_mass * mass_ratio
                m.body_inertia[pen_body] = base_pen_inertia * mass_ratio
                cur_r = 0.5 * (state["pen_diam_mm"] / 1000.0)
                m.geom_size[pen_geom, 0] = cur_r
                m.opt.gravity[2] = -9.81 * state["gravity_scale"]
                fric_scale = state["friction_scale"]
                act_noise = state["action_noise"]
                auto_combo = state["auto_combo"]
                auto_respawn = state["auto_respawn"]
                policy_mode = state["policy_mode"]

                if auto_combo and not state["dropped"] and (state["t_alive"] - state["seg_start_t"] >= 4.0):
                    state["skill_id"] = (state["skill_id"] + 1) % NUM_SKILLS
                    state["seg_signed"] = 0.0
                    state["seg_start_t"] = state["t_alive"]
                sk = state["skill_id"]
                state["skill_name"] = SKILL_LABELS[sk]

            if paused:
                viewer.sync()
                time.sleep(0.02)
                continue

            if state["dropped"]:
                if auto_respawn and drop_time is not None and (time.perf_counter() - drop_time >= 1.1):
                    with lock:
                        reset_env(int(rng_ctrl.integers(100000, 999999)), in_hand=False)
                viewer.sync()
                time.sleep(0.02)
                continue

            pen_pos = d.qpos[22:25].astype(np.float32)
            ax_cur = shaft_np(d.qpos[25:]).astype(np.float32)
            tips = np.array([d.xpos[b] for b in FINGERTIP_BODIES], dtype=np.float32)
            tip_dists = np.linalg.norm(tips - pen_pos[None, :], axis=-1) * 4.0
            cmd_oh = np.zeros(NUM_SKILLS, dtype=np.float32)
            cmd_oh[sk] = 1.0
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
                    cmd_oh,
                    np.array([min(air_pending / 20.0, 1.5)], dtype=np.float32),
                ]
            )
            act = suite.act(obs, sk, policy_mode)
            if act_noise > 0.0:
                act = np.clip(act + rng_ctrl.normal(0.0, act_noise, size=ACT_DIM).astype(np.float32), -1.0, 1.0)
            q_target = ema * q_target + (1.0 - ema) * np.clip(q_base + act_scale * act, act_low, act_high)
            d.ctrl[::2] = q_target

            dtheta_step = 0.0
            dropped_now = False
            touched_fingers = {f: False for f in ("thumb", "index", "middle", "ring", "little")}

            sub_dt_real = (RL_DT / 8.0) / max(0.05, sim_speed)
            for sub_i in range(ACTION_REPEAT * 4):
                t_sub = time.perf_counter()
                m.dof_frictionloss[:22] = fric_scale * (dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2)))
                mujoco.mj_step(m, d)

                for ci in range(d.ncon):
                    c = d.contact[ci]
                    if c.dist <= 0.001 and (c.geom1 == pen_geom or c.geom2 == pen_geom):
                        other = c.geom2 if c.geom1 == pen_geom else c.geom1
                        fn = geom_finger.get(int(other))
                        if fn:
                            touched_fingers[fn] = True

                ax = shaft_np(d.qpos[25:])
                bottom = float(d.qpos[24]) - cur_r * float(np.sqrt(max(0.0, 1.0 - float(ax[2]) ** 2))) - pen_half * abs(float(ax[2]))
                if bottom <= 0.0 or not np.isfinite(d.qpos).all():
                    dropped_now = True
                    drop_time = time.perf_counter()
                    break
                xy = complex(float(ax[0]), float(ax[1]))
                dtheta_step += (np.conj(prev_xy) * xy).imag
                prev_xy = xy

                if sub_i % 2 == 1:
                    viewer.sync()
                rem = sub_dt_real - (time.perf_counter() - t_sub)
                if rem > 0:
                    time.sleep(rem)

            pen_p = d.qpos[22:25]
            ax_end = shaft_np(d.qpos[25:])
            tilt_deg = float(np.degrees(np.arcsin(np.clip(abs(float(ax_end[2])), 0.0, 1.0))))
            min_td2 = float(np.min([np.linalg.norm(d.xpos[b] - pen_p) for b in FINGERTIP_BODIES]))
            is_air = False
            new_catch = 0
            if sk == 2 and not dropped_now:
                if min_td2 > 0.045 and pen_p[2] > 0.155:
                    is_air = True
                    air_steps += 1
                    air_pending = min(32.0, air_pending + 4.0)
                elif min_td2 < 0.042 and pen_p[2] < 0.152 and air_steps >= 2:
                    new_catch = 1
                    air_steps = 0
                    air_pending = 0.0
            else:
                air_steps = 0
                air_pending = 0.0

            with lock:
                state["t_alive"] += RL_DT
                state["seg_signed"] += dtheta_step
                state["seg_turns"] = -state["seg_signed"] / (2.0 * np.pi)
                omega_dir = -dtheta_step / RL_DT
                state["rpm"] = 0.75 * state["rpm"] + 0.25 * (omega_dir * 60.0 / (2.0 * np.pi))
                state["tilt_deg"] = tilt_deg
                state["z_cm"] = float(pen_p[2]) * 100.0
                state["aerial_catches"] += new_catch
                state["is_airborne"] = is_air
                state["dropped"] = dropped_now
                state["contacts"] = touched_fingers

            viewer.sync()

    server.shutdown()


if __name__ == "__main__":
    main()
