"""Generate publication-grade SVGs for Chapter 5.3 (Manipulator Model-Based Control)."""

from __future__ import annotations

from pathlib import Path
import numpy as np

# Exact 2R physical parameters matching code/control/test_control_algorithms.py
L1, L2 = 0.5, 0.4
M1, M2 = 2.0, 1.0
LC1, LC2 = 0.25, 0.20
I1 = M1 * L1**2 / 12.0
I2 = M2 * L2**2 / 12.0
G_ACC = 9.81

A_2R = I1 + I2 + M1 * LC1**2 + M2 * (L1**2 + LC2**2)
B_2R = M2 * L1 * LC2
D_2R = I2 + M2 * LC2**2

FONT_STACK = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"
OUT_DIR = Path("docs/assets/figures")


def dynamics_2r(q: np.ndarray, dq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q1, q2 = float(q[0]), float(q[1])
    dq1, dq2 = float(dq[0]), float(dq[1])
    c2, s2 = np.cos(q2), np.sin(q2)
    M = np.array([[A_2R + 2.0 * B_2R * c2, D_2R + B_2R * c2], [D_2R + B_2R * c2, D_2R]])
    C = np.array([[-B_2R * s2 * dq2, -B_2R * s2 * (dq1 + dq2)], [B_2R * s2 * dq1, 0.0]])
    G = np.array(
        [
            (M1 * LC1 + M2 * L1) * G_ACC * np.cos(q1) + M2 * G_ACC * LC2 * np.cos(q1 + q2),
            M2 * G_ACC * LC2 * np.cos(q1 + q2),
        ]
    )
    return M, C, G


def ref_traj(t: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = 2.0
    qd = np.array([0.5 * np.sin(w * t), np.pi / 2.0 + 0.3 * np.sin(w * t)])
    dqd = np.array([0.5 * w * np.cos(w * t), 0.3 * w * np.cos(w * t)])
    ddqd = np.array([-0.5 * w**2 * np.sin(w * t), -0.3 * w**2 * np.sin(w * t)])
    return qd, dqd, ddqd


def simulate_2r(mode: str, mass_scale: float = 1.0, t_end: float = 3.0, dt: float = 0.002):
    n_steps = int(t_end / dt) + 1
    ts = np.linspace(0.0, t_end, n_steps)
    q = np.array([0.25, np.pi / 2.0 - 0.15])
    dq = np.array([0.0, 0.0])

    # Gains: PD/PD+G in torque domain; CTC in acceleration domain (wn=8, zeta=1)
    Kp_tau = np.diag([45.0, 18.0])
    Kd_tau = np.diag([10.0, 4.0])
    Kp_acc = np.diag([64.0, 64.0])
    Kd_acc = np.diag([16.0, 16.0])

    def ctrl_tau(t: float, q_cur: np.ndarray, dq_cur: np.ndarray) -> np.ndarray:
        qd, dqd, ddqd = ref_traj(t)
        e = qd - q_cur
        de = dqd - dq_cur
        M_true, C_true, G_true = dynamics_2r(q_cur, dq_cur)
        M_hat = mass_scale * M_true
        h_hat = mass_scale * (C_true @ dq_cur + G_true)
        if mode == "pd":
            return Kp_tau @ e + Kd_tau @ de
        if mode == "pdg":
            return Kp_tau @ e + Kd_tau @ de + G_hat_only(q_cur, mass_scale)
        if mode == "ctc":
            u = ddqd + Kp_acc @ e + Kd_acc @ de
            return M_hat @ u + h_hat
        raise ValueError(mode)

    def G_hat_only(q_cur: np.ndarray, scale: float) -> np.ndarray:
        _, _, G_t = dynamics_2r(q_cur, np.zeros(2))
        return scale * G_t

    def rhs(t: float, state: np.ndarray) -> np.ndarray:
        qc, dqc = state[:2], state[2:]
        M, C, G = dynamics_2r(qc, dqc)
        tau = ctrl_tau(t, qc, dqc)
        ddq = np.linalg.solve(M, tau - C @ dqc - G)
        return np.concatenate([dqc, ddq])

    state = np.concatenate([q, dq])
    q1_hist = np.zeros(n_steps)
    e1_hist = np.zeros(n_steps)
    de1_hist = np.zeros(n_steps)
    qd1_hist = np.zeros(n_steps)

    for k, t in enumerate(ts):
        qd, dqd, _ = ref_traj(t)
        q1_hist[k] = state[0]
        qd1_hist[k] = qd[0]
        e1_hist[k] = qd[0] - state[0]
        de1_hist[k] = dqd[0] - state[2]
        if k + 1 < n_steps:
            k1 = rhs(t, state)
            k2 = rhs(t + 0.5 * dt, state + 0.5 * dt * k1)
            k3 = rhs(t + 0.5 * dt, state + 0.5 * dt * k2)
            k4 = rhs(t + dt, state + dt * k3)
            state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    return ts, qd1_hist, q1_hist, e1_hist, de1_hist


def polyline_str(xs: np.ndarray, ys: np.ndarray, stride: int = 10) -> str:
    pts = [f"{xs[i]:.1f},{ys[i]:.1f}" for i in range(0, len(xs), stride)]
    if (len(xs) - 1) % stride != 0:
        pts.append(f"{xs[-1]:.1f},{ys[-1]:.1f}")
    return " ".join(pts)


def gen_svg_1_tracking() -> None:
    """1. 2R arm tracking: Pure PD vs PD+G vs CTC."""
    ts, qd1, q1_pd, _, _ = simulate_2r("pd")
    _, _, q1_pdg, _, _ = simulate_2r("pdg")
    _, _, q1_ctc, _, _ = simulate_2r("ctc")

    # Plot area: x in [76, 536], y in [68, 282]
    px0, px1 = 76.0, 536.0
    py0, py1 = 68.0, 282.0  # y_max=+0.7, y_min=-0.9
    ymin, ymax = -0.9, 0.7

    def mx(t_val):
        return px0 + (t_val / 3.0) * (px1 - px0)

    def my(q_val):
        return py1 - (q_val - ymin) / (ymax - ymin) * (py1 - py0)

    y_zero = my(0.0)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 350" width="880" height="350" style="font-family: {FONT_STACK};">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>
  <rect x="4" y="4" width="872" height="342" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="440" y="34" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">平面 2R 机械臂关节 1 正弦轨迹跟踪对照：纯 PD vs PD+G vs CTC</text>

  <!-- Plot canvas -->
  <rect x="20" y="50" width="536" height="282" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>

  <!-- Gridlines -->
  <line x1="{mx(1.0):.1f}" y1="{py0:.1f}" x2="{mx(1.0):.1f}" y2="{py1:.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{mx(2.0):.1f}" y1="{py0:.1f}" x2="{mx(2.0):.1f}" y2="{py1:.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{mx(3.0):.1f}" y1="{py0:.1f}" x2="{mx(3.0):.1f}" y2="{py1:.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{px0:.1f}" y1="{my(0.5):.1f}" x2="{px1:.1f}" y2="{my(0.5):.1f}" stroke="#e2e8f0" stroke-width="1"/>
  <line x1="{px0:.1f}" y1="{y_zero:.1f}" x2="{px1:.1f}" y2="{y_zero:.1f}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="{px0:.1f}" y1="{my(-0.5):.1f}" x2="{px1:.1f}" y2="{my(-0.5):.1f}" stroke="#e2e8f0" stroke-width="1"/>

  <!-- Axes -->
  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px1 + 10:.1f}" y2="{py1:.1f}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>
  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px0:.1f}" y2="{py0 - 10:.1f}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>

  <!-- Axis ticks -->
  <text x="{mx(0.0):.1f}" y="302" text-anchor="middle" font-size="12.5" fill="#475569">0.0</text>
  <text x="{mx(1.0):.1f}" y="302" text-anchor="middle" font-size="12.5" fill="#475569">1.0</text>
  <text x="{mx(2.0):.1f}" y="302" text-anchor="middle" font-size="12.5" fill="#475569">2.0</text>
  <text x="{mx(3.0):.1f}" y="302" text-anchor="middle" font-size="12.5" fill="#475569">3.0</text>
  <text x="68" y="{my(0.5) + 4:.1f}" text-anchor="end" font-size="12.5" fill="#475569">0.5</text>
  <text x="68" y="{y_zero + 4:.1f}" text-anchor="end" font-size="12.5" fill="#475569">0.0</text>
  <text x="68" y="{my(-0.5) + 4:.1f}" text-anchor="end" font-size="12.5" fill="#475569">-0.5</text>

  <text x="306" y="324" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">时间 t (s)</text>
  <text x="34" y="176" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b" transform="rotate(-90 34 176)">关节 1 转角 q₁ (rad)</text>

  <!-- Curves -->
  <polyline fill="none" stroke="#dc2626" stroke-width="2.2" points="{polyline_str(mx(ts), my(q1_pd))}"/>
  <polyline fill="none" stroke="#d97706" stroke-width="2.3" points="{polyline_str(mx(ts), my(q1_pdg))}"/>
  <polyline fill="none" stroke="#0d9488" stroke-width="2.6" points="{polyline_str(mx(ts), my(q1_ctc))}"/>
  <polyline fill="none" stroke="#0f172a" stroke-width="1.8" stroke-dasharray="6,4" points="{polyline_str(mx(ts), my(qd1))}"/>

  <!-- Droop callout at t=0.785 (peak) -->
  <line x1="{mx(0.785):.1f}" y1="{my(0.5):.1f}" x2="{mx(0.785):.1f}" y2="{my(q1_pd[int(0.785/0.002)]):.1f}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="3,2"/>
  <text x="{mx(0.785) + 10:.1f}" y="{my(0.32):.1f}" font-size="12" font-weight="600" fill="#dc2626">重力垂坠静差</text>

  <!-- Right legend & summary card -->
  <rect x="572" y="50" width="288" height="282" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>
  <text x="590" y="78" font-size="14" font-weight="700" fill="#0f172a">三类控制器动态特征</text>

  <line x1="590" y1="104" x2="620" y2="104" stroke="#0f172a" stroke-width="2" stroke-dasharray="6,4"/>
  <text x="630" y="109" font-size="13" font-weight="600" fill="#0f172a">期望轨迹 q<tspan dy="3" font-size="10">d1</tspan><tspan dy="-3">(t) = 0.5 sin(2t)</tspan></text>

  <line x1="590" y1="138" x2="620" y2="138" stroke="#dc2626" stroke-width="2.4"/>
  <text x="630" y="143" font-size="13" font-weight="700" fill="#dc2626">纯 PD（无重力补偿）</text>
  <text x="630" y="162" font-size="12" fill="#475569">必须靠下垂误差托住连杆重量</text>

  <line x1="590" y1="192" x2="620" y2="192" stroke="#d97706" stroke-width="2.4"/>
  <text x="630" y="197" font-size="13" font-weight="700" fill="#b45309">PD + G（加重力补偿）</text>
  <text x="630" y="216" font-size="12" fill="#475569">消除静态垂坠，保留加减速滞后</text>

  <line x1="590" y1="246" x2="620" y2="246" stroke="#0d9488" stroke-width="2.8"/>
  <text x="630" y="251" font-size="13" font-weight="700" fill="#0f766e">CTC（加速度层逆动力学）</text>
  <text x="630" y="270" font-size="12" fill="#475569">精确抵消惯量与偏置，重合跟踪</text>

  <line x1="590" y1="290" x2="842" y2="290" stroke="#e2e8f0" stroke-width="1"/>
  <text x="590" y="314" font-size="12" fill="#334155">初值偏差 q₁(0)=0.25 rad，ωₙ=8, ζ=1</text>
</svg>
'''
    (OUT_DIR / "ctrl_2r_pdg_vs_ctc_tracking.svg").write_text(svg, encoding="utf-8")


def gen_svg_2_coupling() -> None:
    """2. Scheme B (Torque PD) vs CTC inertia coupling bar comparison on 2R right-angle pose."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 330" width="880" height="330" style="font-family: {FONT_STACK};">
  <rect x="4" y="4" width="872" height="322" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="440" y="34" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">2R 直角构型惯性耦合对照：仅关节 1 存在误差 e = [0.1, 0]ᵀ rad</text>

  <!-- Left panel: Scheme B / Torque PD -->
  <rect x="20" y="52" width="410" height="236" rx="10" fill="#ffffff" stroke="#fecaca" stroke-width="1.5"/>
  <text x="225" y="80" text-anchor="middle" font-size="14" font-weight="700" fill="#b91c1c">方案 B / 力矩 PD（反馈未乘 M）</text>
  <text x="225" y="102" text-anchor="middle" font-size="12.5" fill="#475569">净力矩 τ = [1.00, 0.00]ᵀ N·m → 经 M⁻¹ 耦合</text>

  <!-- Zero axis at x=210 -->
  <line x1="210" y1="122" x2="210" y2="236" stroke="#475569" stroke-width="1.5"/>
  <text x="210" y="254" text-anchor="middle" font-size="12" fill="#64748b">0 rad/s²</text>

  <!-- Joint 1: +2.4 -> scale 42 px per rad/s^2 -> width=100.8 -->
  <text x="198" y="156" text-anchor="end" font-size="13" font-weight="600" fill="#1e293b">关节 1 加速度</text>
  <rect x="210" y="136" width="101" height="28" rx="4" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
  <text x="319" y="155" font-size="13" font-weight="700" fill="#1d4ed8">+2.40</text>

  <!-- Joint 2: -2.4 -> left of 210 -->
  <text x="222" y="210" text-anchor="start" font-size="13" font-weight="600" fill="#b91c1c">关节 2 寄生甩动</text>
  <rect x="109" y="190" width="101" height="28" rx="4" fill="#fee2e2" stroke="#dc2626" stroke-width="1.6"/>
  <text x="101" y="209" text-anchor="end" font-size="13" font-weight="700" fill="#dc2626">-2.40</text>

  <text x="225" y="276" text-anchor="middle" font-size="12.5" fill="#991b1b">非对角元 (M⁻¹)₂₁ = -2.4 把关节 1 误差甩给关节 2</text>

  <!-- Right panel: CTC -->
  <rect x="450" y="52" width="410" height="236" rx="10" fill="#ffffff" stroke="#99f6e4" stroke-width="1.5"/>
  <text x="655" y="80" text-anchor="middle" font-size="14" font-weight="700" fill="#0f766e">计算力矩控制 CTC（反馈左乘 M）</text>
  <text x="655" y="102" text-anchor="middle" font-size="12.5" fill="#475569">净力矩 τ = M u = [0.47, 0.053]ᵀ N·m → 精确解耦</text>

  <!-- Zero axis at x=640 -->
  <line x1="640" y1="122" x2="640" y2="236" stroke="#475569" stroke-width="1.5"/>
  <text x="640" y="254" text-anchor="middle" font-size="12" fill="#64748b">0 rad/s²</text>

  <!-- Joint 1: +1.0 -> unified scale 42 px per rad/s^2 -> width=42 -->
  <text x="628" y="156" text-anchor="end" font-size="13" font-weight="600" fill="#1e293b">关节 1 加速度</text>
  <rect x="640" y="136" width="42" height="28" rx="4" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.6"/>
  <text x="690" y="155" font-size="13" font-weight="700" fill="#0f766e">+1.00 rad/s²</text>

  <!-- Joint 2: 0.0 -->
  <text x="628" y="210" text-anchor="end" font-size="13" font-weight="600" fill="#0f766e">关节 2 加速度</text>
  <rect x="640" y="190" width="8" height="28" rx="3" fill="#0d9488"/>
  <text x="656" y="209" font-size="13" font-weight="700" fill="#0f766e">0.00（完全静止）</text>

  <text x="655" y="276" text-anchor="middle" font-size="12.5" fill="#0f766e">关节 2 主动出力 0.0533 N·m 精确抵消惯性耦合</text>

  <!-- Bottom takeaway -->
  <text x="440" y="312" text-anchor="middle" font-size="12.5" font-weight="600" fill="#334155">同比例尺对比：CTC 先在加速度层求 u = Kₚe，再乘 M(q) 生成耦合力矩，彻底切断关节 2 串扰</text>
</svg>
'''
    (OUT_DIR / "ctrl_2r_scheme_b_vs_ctc_coupling.svg").write_text(svg, encoding="utf-8")


def gen_svg_3_ctc_phase() -> None:
    """3. CTC Error Phase Plane: Exact Model vs 12% Mass Underestimation."""
    _, _, _, e1_ex, de1_ex = simulate_2r("ctc", mass_scale=1.0)
    _, _, _, e1_mm, de1_mm = simulate_2r("ctc", mass_scale=0.88)

    px0, px1 = 76.0, 526.0  # e1 in [-0.30, 0.15]
    py0, py1 = 68.0, 282.0  # de1 in [-0.8, 2.2]
    xmin, xmax = -0.30, 0.15
    ymin, ymax = -0.8, 2.2

    def mx(v):
        return px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)

    def my(v):
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    x0_line = mx(0.0)
    y0_line = my(0.0)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 350" width="880" height="350" style="font-family: {FONT_STACK};">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>
  <rect x="4" y="4" width="872" height="342" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="440" y="34" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">CTC 误差相平面 (e₁, ė₁)：精确模型指数归零 vs 惯量低估 12% 残差追踪环</text>

  <!-- Plot canvas -->
  <rect x="20" y="50" width="526" height="282" rx="8" fill="#ffffff" stroke="#ddd6fe" stroke-width="1.3"/>

  <!-- Origin crosshairs -->
  <line x1="{x0_line:.1f}" y1="{py0:.1f}" x2="{x0_line:.1f}" y2="{py1:.1f}" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="4,3"/>
  <line x1="{px0:.1f}" y1="{y0_line:.1f}" x2="{px1:.1f}" y2="{y0_line:.1f}" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="4,3"/>

  <!-- Axes -->
  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px1 + 10:.1f}" y2="{py1:.1f}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>
  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px0:.1f}" y2="{py0 - 10:.1f}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>

  <!-- Ticks -->
  <text x="{mx(-0.30):.1f}" y="302" text-anchor="middle" font-size="12.5" fill="#475569">-0.30</text>
  <text x="{mx(-0.15):.1f}" y="302" text-anchor="middle" font-size="12.5" fill="#475569">-0.15</text>
  <text x="{mx(0.00):.1f}" y="302" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a">0.00</text>
  <text x="{mx(0.15):.1f}" y="302" text-anchor="middle" font-size="12.5" fill="#475569">0.15</text>

  <text x="68" y="{my(-0.5) + 4:.1f}" text-anchor="end" font-size="12.5" fill="#475569">-0.5</text>
  <text x="68" y="{my(0.0) + 4:.1f}" text-anchor="end" font-size="12.5" font-weight="600" fill="#0f172a">0.0</text>
  <text x="68" y="{my(1.0) + 4:.1f}" text-anchor="end" font-size="12.5" fill="#475569">1.0</text>
  <text x="68" y="{my(2.0) + 4:.1f}" text-anchor="end" font-size="12.5" fill="#475569">2.0</text>

  <text x="301" y="324" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b">位置误差 e₁ (rad)</text>
  <text x="34" y="176" text-anchor="middle" font-size="13" font-weight="600" fill="#1e293b" transform="rotate(-90 34 176)">速度误差 ė₁ (rad/s)</text>

  <!-- Phase trajectories -->
  <polyline fill="none" stroke="#0d9488" stroke-width="2.6" points="{polyline_str(mx(e1_ex), my(de1_ex), stride=6)}"/>
  <polyline fill="none" stroke="#6d28d9" stroke-width="2.3" stroke-dasharray="6,3" points="{polyline_str(mx(e1_mm), my(de1_mm), stride=6)}"/>

  <!-- Start & Origin markers -->
  <circle cx="{mx(e1_ex[0]):.1f}" cy="{my(de1_ex[0]):.1f}" r="4.5" fill="#2563eb"/>
  <text x="{mx(e1_ex[0]) + 10:.1f}" y="{my(de1_ex[0]) - 8:.1f}" font-size="12" font-weight="600" fill="#1d4ed8">初始误差点</text>

  <circle cx="{x0_line:.1f}" cy="{y0_line:.1f}" r="4.8" fill="#0f172a" stroke="#ffffff" stroke-width="1.4"/>
  <text x="{x0_line - 12:.1f}" y="{y0_line + 20:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#0f172a">原点 (0, 0)</text>

  <!-- Right summary card -->
  <rect x="562" y="50" width="298" height="282" rx="8" fill="#ffffff" stroke="#ddd6fe" stroke-width="1.3"/>
  <text x="580" y="78" font-size="14" font-weight="700" fill="#0f172a">模型失配与等效扰动机理</text>

  <line x1="580" y1="108" x2="612" y2="108" stroke="#0d9488" stroke-width="2.6"/>
  <text x="622" y="113" font-size="13" font-weight="700" fill="#0f766e">精确模型 (M̂ = M, ĥ = h)</text>
  <text x="622" y="133" font-size="12" fill="#475569">相轨线沿直线指数收敛至原点</text>

  <line x1="580" y1="168" x2="612" y2="168" stroke="#6d28d9" stroke-width="2.4" stroke-dasharray="6,3"/>
  <text x="622" y="173" font-size="13" font-weight="700" fill="#6d28d9">质量参数低估 12%</text>
  <text x="622" y="193" font-size="12" fill="#475569">未抵消残差迫使误差停留在闭合环</text>

  <rect x="578" y="214" width="266" height="98" rx="6" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
  <text x="711" y="240" text-anchor="middle" font-size="13.5" font-weight="700" fill="#4c1d95">ë + K<tspan dy="3" font-size="10">d</tspan><tspan dy="-3">ė + K</tspan><tspan dy="3" font-size="10">p</tspan><tspan dy="-3">e = -d</tspan></text>
  <text x="711" y="268" text-anchor="middle" font-size="12" fill="#334155">常值失配/外力导致稳态偏移</text>
  <text x="711" y="294" text-anchor="middle" font-size="12.5" font-weight="600" fill="#4c1d95">e<tspan dy="3" font-size="10">*</tspan><tspan dy="-3"> = -K</tspan><tspan dy="3" font-size="10">p</tspan><tspan dy="-3">⁻¹ d₀（需积分或观测器补偿）</tspan></text>
</svg>
'''
    (OUT_DIR / "ctrl_ctc_mismatch_phase_plane.svg").write_text(svg, encoding="utf-8")


def gen_svg_4_osc_ellipsoid() -> None:
    """4. OSC 2R right-angle pose + Operational-space inertia Lambda & mobility A ellipses."""
    # Left panel shows actual 2R arm at q=[0, pi/2]:
    # Shoulder (0, 0) -> Elbow (0.5, 0) -> TCP (0.5, 0.4)
    # Map world (x, y) to canvas: origin at (120, 250), scale = 260 px/m
    # Shoulder=(120, 250), Elbow=(250, 250), TCP=(250, 146)
    sx, sy = 120.0, 250.0
    ex, ey = 250.0, 250.0
    tx, ty = 250.0, 146.0

    # At TCP (250, 146):
    # Mobility A = diag(3.0, 0.6) -> rx=126, ry=25.2 (5:1 ratio)
    # Inertia Lambda = diag(0.333, 1.667) -> rx=18, ry=90 (1:5 ratio)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 350" width="880" height="350" style="font-family: {FONT_STACK};">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0d9488"/></marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2563eb"/></marker>
  </defs>
  <rect x="4" y="4" width="872" height="342" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="440" y="34" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">2R 直角构型 q = [0, π/2]ᵀ：末端操作空间惯量椭圆 Λ 与机动度椭圆 A</text>

  <!-- Left panel: 2R Arm + Ellipses -->
  <rect x="20" y="50" width="496" height="282" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.3"/>

  <!-- World axes from shoulder -->
  <line x1="{sx - 24:.0f}" y1="{sy:.0f}" x2="430" y2="{sy:.0f}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="{sx:.0f}" y1="{sy + 24:.0f}" x2="{sx:.0f}" y2="72" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>
  <text x="438" y="{sy + 4:.0f}" font-size="12" fill="#64748b">X</text>
  <text x="{sx:.0f}" y="66" text-anchor="middle" font-size="12" fill="#64748b">Y</text>

  <!-- Ellipses centered at TCP (250, 146) -->
  <ellipse cx="{tx:.0f}" cy="{ty:.0f}" rx="126" ry="25" fill="#ccfbf1" fill-opacity="0.60" stroke="#0d9488" stroke-width="2.2"/>
  <ellipse cx="{tx:.0f}" cy="{ty:.0f}" rx="18" ry="86" fill="#dbeafe" fill-opacity="0.55" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,3"/>

  <!-- 2R Links -->
  <line x1="{sx:.0f}" y1="{sy:.0f}" x2="{ex:.0f}" y2="{ey:.0f}" stroke="#334155" stroke-width="6" stroke-linecap="round"/>
  <line x1="{ex:.0f}" y1="{ey:.0f}" x2="{tx:.0f}" y2="{ty:.0f}" stroke="#475569" stroke-width="5" stroke-linecap="round"/>
  <circle cx="{sx:.0f}" cy="{sy:.0f}" r="7" fill="#0f172a"/>
  <circle cx="{ex:.0f}" cy="{ey:.0f}" r="6" fill="#334155" stroke="#ffffff" stroke-width="1.5"/>
  <circle cx="{tx:.0f}" cy="{ty:.0f}" r="5.5" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>

  <!-- Direction arrows at TCP -->
  <line x1="{tx:.0f}" y1="{ty:.0f}" x2="{tx + 122:.0f}" y2="{ty:.0f}" stroke="#0d9488" stroke-width="2.2" marker-end="url(#arr-teal)"/>
  <line x1="{tx:.0f}" y1="{ty:.0f}" x2="{tx:.0f}" y2="{ty - 82:.0f}" stroke="#2563eb" stroke-width="2.2" marker-end="url(#arr-blue)"/>

  <!-- Labels -->
  <text x="120" y="286" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">肩关节 q₁=0</text>
  <text x="250" y="286" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">肘关节 q₂=π/2</text>
  <text x="185" y="242" text-anchor="middle" font-size="12" fill="#475569">L₁=0.5 m</text>
  <text x="292" y="210" font-size="12" fill="#475569">L₂=0.4 m</text>

  <text x="390" y="138" font-size="12.5" font-weight="700" fill="#0f766e">Aₓ = 3.0</text>
  <text x="390" y="158" font-size="12" fill="#0f766e">轻腕易摆动</text>

  <text x="332" y="80" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1d4ed8">Λᵧ = 1.667 kg</text>
  <text x="332" y="99" text-anchor="middle" font-size="12" fill="#1d4ed8">顶肩轴，沉重 5×</text>

  <!-- Right interpretation card -->
  <rect x="532" y="50" width="328" height="282" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.3"/>
  <text x="550" y="78" font-size="14" font-weight="700" fill="#0f172a">方向惯量各向异性解读</text>

  <line x1="550" y1="108" x2="582" y2="108" stroke="#2563eb" stroke-width="2.4" stroke-dasharray="6,3"/>
  <text x="592" y="113" font-size="13" font-weight="700" fill="#1d4ed8">等效惯量 Λ = (J M⁻¹ Jᵀ)⁻¹</text>
  <text x="592" y="133" font-size="12.5" fill="#334155">Λₓ = 0.333 kg，Λᵧ = 1.667 kg</text>

  <line x1="550" y1="168" x2="582" y2="168" stroke="#0d9488" stroke-width="2.6"/>
  <text x="592" y="173" font-size="13" font-weight="700" fill="#0f766e">末端机动度 A = J M⁻¹ Jᵀ</text>
  <text x="592" y="193" font-size="12.5" fill="#334155">施加 1 N 净力：X 加速 3.0，Y 仅 0.6</text>

  <rect x="548" y="216" width="296" height="98" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.2"/>
  <text x="696" y="242" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1e3a8a">OSC 核心：F = Λ(q) a* + η</text>
  <text x="696" y="268" text-anchor="middle" font-size="12" fill="#334155">普通笛卡尔 PD 不乘 Λ，轻轴过冲、重轴迟钝</text>
  <text x="696" y="294" text-anchor="middle" font-size="12" fill="#1e40af">乘上 Λ(q) 后，X 与 Y 方向获得一致响应带宽</text>
</svg>
'''
    (OUT_DIR / "ctrl_osc_inertia_ellipsoid.svg").write_text(svg, encoding="utf-8")


def gen_svg_5_nullspace_leakage() -> None:
    """5. OSC 1D-X primary task nullspace leakage bar chart."""
    # Scale: 0 to 8 m/s^2 -> x from 195 to 475 (35 px per m/s^2)
    x0 = 195.0
    scale = 35.0
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 320" width="880" height="320" style="font-family: {FONT_STACK};">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>
  <rect x="4" y="4" width="872" height="312" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="440" y="34" text-anchor="middle" font-size="15.5" font-weight="700" fill="#0f172a">2R 臂 1D-X 主任务下三种零空间投影的加速度泄漏（τ₀ = [1, 0]ᵀ N·m）</text>

  <!-- Left chart panel -->
  <rect x="20" y="50" width="548" height="252" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.3"/>

  <!-- Gridlines -->
  <line x1="{x0 + 2*scale:.1f}" y1="74" x2="{x0 + 2*scale:.1f}" y2="246" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{x0 + 4*scale:.1f}" y1="74" x2="{x0 + 4*scale:.1f}" y2="246" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{x0 + 6*scale:.1f}" y1="74" x2="{x0 + 6*scale:.1f}" y2="246" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{x0 + 8*scale:.1f}" y1="74" x2="{x0 + 8*scale:.1f}" y2="246" stroke="#f1f5f9" stroke-width="1"/>

  <!-- Axes -->
  <line x1="{x0:.1f}" y1="74" x2="{x0:.1f}" y2="246" stroke="#334155" stroke-width="1.5"/>
  <line x1="{x0:.1f}" y1="246" x2="{x0 + 8*scale + 22:.1f}" y2="246" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>

  <!-- X ticks -->
  <text x="{x0:.1f}" y="266" text-anchor="middle" font-size="12.5" fill="#475569">0</text>
  <text x="{x0 + 2*scale:.1f}" y="266" text-anchor="middle" font-size="12.5" fill="#475569">2</text>
  <text x="{x0 + 4*scale:.1f}" y="266" text-anchor="middle" font-size="12.5" fill="#475569">4</text>
  <text x="{x0 + 6*scale:.1f}" y="266" text-anchor="middle" font-size="12.5" fill="#475569">6</text>
  <text x="{x0 + 8*scale:.1f}" y="266" text-anchor="middle" font-size="12.5" fill="#475569">8</text>
  <text x="345" y="290" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1e293b">主任务 X 向加速度泄漏 Jₓ M⁻¹ τₙᵤₗₗ (m/s²)</text>

  <!-- Bar 1: Forgot transpose +7.50 -->
  <text x="184" y="108" text-anchor="end" font-size="13" font-weight="700" fill="#b45309">漏写转置 N τ₀</text>
  <rect x="{x0:.1f}" y="88" width="{7.5*scale:.1f}" height="30" rx="5" fill="#fef3c7" stroke="#d97706" stroke-width="1.6"/>
  <text x="{x0 + 7.5*scale + 10:.1f}" y="108" font-size="13" font-weight="700" fill="#b45309">+7.50 m/s²</text>

  <!-- Bar 2: Kinematic pinv +3.75 -->
  <text x="184" y="164" text-anchor="end" font-size="13" font-weight="700" fill="#dc2626">运动学伪逆 Nₖᵀ τ₀</text>
  <rect x="{x0:.1f}" y="144" width="{3.75*scale:.1f}" height="30" rx="5" fill="#fee2e2" stroke="#dc2626" stroke-width="1.6"/>
  <text x="{x0 + 3.75*scale + 10:.1f}" y="164" font-size="13" font-weight="700" fill="#dc2626">+3.75 m/s²</text>

  <!-- Bar 3: Dynamically consistent 0.00 -->
  <text x="184" y="220" text-anchor="end" font-size="13" font-weight="700" fill="#0f766e">动态一致 Nᵀ τ₀</text>
  <rect x="{x0:.1f}" y="200" width="8" height="30" rx="3" fill="#0d9488"/>
  <text x="{x0 + 18:.1f}" y="220" font-size="13" font-weight="700" fill="#0f766e">0.00 m/s²（严格零泄漏）</text>

  <!-- Right math verification card -->
  <rect x="584" y="50" width="276" height="252" rx="8" fill="#ffffff" stroke="#99f6e4" stroke-width="1.3"/>
  <text x="602" y="78" font-size="14" font-weight="700" fill="#0f172a">动态一致零空间判据</text>

  <rect x="600" y="94" width="244" height="58" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.2"/>
  <text x="722" y="118" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f766e">J M⁻¹ Nᵀ = 0</text>
  <text x="722" y="140" text-anchor="middle" font-size="12" fill="#115e59">N = I - J̄ J，J̄ = M⁻¹ Jᵀ Λ</text>

  <text x="602" y="180" font-size="12.5" font-weight="700" fill="#b91c1c">1. 为什么不能用运动学伪逆？</text>
  <text x="602" y="200" font-size="12" fill="#475569">只保速度正交，力矩经 M⁻¹ 仍漏出</text>

  <text x="602" y="232" font-size="12.5" font-weight="700" fill="#b45309">2. 为什么绝不能漏写转置 Nᵀ？</text>
  <text x="602" y="252" font-size="12" fill="#475569">欧氏内积下 N ≠ Nᵀ，漏转置更糟</text>

  <text x="602" y="284" font-size="12.5" font-weight="700" fill="#0f766e">正确公式：τ = Jᵀ F + Nᵀ τ₀</text>
</svg>
'''
    (OUT_DIR / "ctrl_osc_nullspace_leakage.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_svg_1_tracking()
    gen_svg_2_coupling()
    gen_svg_3_ctc_phase()
    gen_svg_4_osc_ellipsoid()
    gen_svg_5_nullspace_leakage()
    print("Generated 5 Chapter 5.3 SVGs successfully.")
