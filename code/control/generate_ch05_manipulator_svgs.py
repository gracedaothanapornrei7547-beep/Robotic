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

FONT_STACK = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', sans-serif"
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

    # Plot area: x in [58, 434], y in [66, 276]
    px0, px1 = 58.0, 434.0
    py0, py1 = 66.0, 276.0  # y_max=+0.7, y_min=-0.9
    ymin, ymax = -0.9, 0.7

    def mx(t_val):
        return px0 + (t_val / 3.0) * (px1 - px0)

    def my(q_val):
        return py1 - (q_val - ymin) / (ymax - ymin) * (py1 - py0)

    y_zero = my(0.0)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 340" width="720" height="340" font-family="{FONT_STACK}">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>
  <rect x="0" y="0" width="720" height="340" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="334" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">平面 2R 机械臂关节 1 正弦轨迹跟踪对照：纯 PD vs PD+G vs CTC</text>

  <!-- Plot canvas -->
  <rect x="14" y="46" width="436" height="278" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>

  <!-- Gridlines -->
  <line x1="{mx(1.0):.1f}" y1="{py0:.1f}" x2="{mx(1.0):.1f}" y2="{py1:.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{mx(2.0):.1f}" y1="{py0:.1f}" x2="{mx(2.0):.1f}" y2="{py1:.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{mx(3.0):.1f}" y1="{py0:.1f}" x2="{mx(3.0):.1f}" y2="{py1:.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{px0:.1f}" y1="{my(0.5):.1f}" x2="{px1:.1f}" y2="{my(0.5):.1f}" stroke="#e2e8f0" stroke-width="1"/>
  <line x1="{px0:.1f}" y1="{y_zero:.1f}" x2="{px1:.1f}" y2="{y_zero:.1f}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="{px0:.1f}" y1="{my(-0.5):.1f}" x2="{px1:.1f}" y2="{my(-0.5):.1f}" stroke="#e2e8f0" stroke-width="1"/>

  <!-- Axes -->
  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px1 + 8:.1f}" y2="{py1:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px0:.1f}" y2="{py0 - 10:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>

  <!-- Axis ticks -->
  <text x="{mx(0.0):.1f}" y="294" text-anchor="middle" font-size="11.5" fill="#475569">0.0</text>
  <text x="{mx(1.0):.1f}" y="294" text-anchor="middle" font-size="11.5" fill="#475569">1.0</text>
  <text x="{mx(2.0):.1f}" y="294" text-anchor="middle" font-size="11.5" fill="#475569">2.0</text>
  <text x="{mx(3.0):.1f}" y="294" text-anchor="middle" font-size="11.5" fill="#475569">3.0</text>
  <text x="52" y="{my(0.5) + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">0.5</text>
  <text x="52" y="{y_zero + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">0.0</text>
  <text x="52" y="{my(-0.5) + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">-0.5</text>

  <text x="246" y="314" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">时间 t (s)</text>
  <text x="27" y="171" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b" transform="rotate(-90 27 171)">关节 1 转角 q₁ (rad)</text>

  <!-- Curves -->
  <polyline fill="none" stroke="#dc2626" stroke-width="2.1" points="{polyline_str(mx(ts), my(q1_pd))}"/>
  <polyline fill="none" stroke="#d97706" stroke-width="2.2" points="{polyline_str(mx(ts), my(q1_pdg))}"/>
  <polyline fill="none" stroke="#0d9488" stroke-width="2.5" points="{polyline_str(mx(ts), my(q1_ctc))}"/>
  <polyline fill="none" stroke="#0f172a" stroke-width="1.7" stroke-dasharray="6,4" points="{polyline_str(mx(ts), my(qd1))}"/>

  <!-- Droop callout at t=0.785 (peak) -->
  <line x1="{mx(0.785):.1f}" y1="{my(0.5):.1f}" x2="{mx(0.785):.1f}" y2="{my(q1_pd[int(0.785/0.002)]):.1f}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="3,2"/>
  <rect x="{mx(0.785) + 12:.1f}" y="{my(0.32) - 13:.1f}" width="78" height="18" rx="3" fill="#ffffff" fill-opacity="0.92"/>
  <text x="{mx(0.785) + 15:.1f}" y="{my(0.32):.1f}" font-size="11.5" font-weight="600" fill="#dc2626">重力垂坠静差</text>

  <!-- Right legend & summary card -->
  <rect x="462" y="46" width="244" height="278" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="476" y="72" font-size="13" font-weight="700" fill="#0f172a">三类控制器动态特征</text>

  <line x1="476" y1="98" x2="502" y2="98" stroke="#0f172a" stroke-width="2" stroke-dasharray="5,3"/>
  <text x="510" y="102" font-size="11.8" font-weight="600" fill="#0f172a">期望 qd1(t) = 0.5 sin(2t)</text>

  <line x1="476" y1="132" x2="502" y2="132" stroke="#dc2626" stroke-width="2.2"/>
  <text x="510" y="136" font-size="12" font-weight="700" fill="#dc2626">纯 PD（无重力补偿）</text>
  <text x="510" y="154" font-size="11.5" fill="#475569">靠下垂误差托住连杆重量</text>

  <line x1="476" y1="186" x2="502" y2="186" stroke="#d97706" stroke-width="2.2"/>
  <text x="510" y="190" font-size="12" font-weight="700" fill="#b45309">PD + G（加重力补偿）</text>
  <text x="510" y="208" font-size="11.5" fill="#475569">消除静态垂坠，仍有滞后</text>

  <line x1="476" y1="240" x2="502" y2="240" stroke="#0d9488" stroke-width="2.5"/>
  <text x="510" y="244" font-size="12" font-weight="700" fill="#0f766e">CTC（加速度逆动力学）</text>
  <text x="510" y="262" font-size="11.5" fill="#475569">抵消惯量与偏置，重合跟踪</text>

  <line x1="476" y1="286" x2="692" y2="286" stroke="#e2e8f0" stroke-width="1"/>
  <text x="476" y="308" font-size="11.5" fill="#334155">初值 q₁(0)=0.25 rad，ωₙ=8, ζ=1</text>
</svg>
'''
    (OUT_DIR / "ctrl_2r_pdg_vs_ctc_tracking.svg").write_text(svg, encoding="utf-8")


def gen_svg_2_coupling() -> None:
    """2. Scheme B (Torque PD) vs CTC inertia coupling bar comparison on 2R right-angle pose."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 318" width="720" height="318" font-family="{FONT_STACK}">
  <rect x="0" y="0" width="720" height="318" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="312" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2R 直角构型惯性耦合对照：仅关节 1 有误差 e = [0.1, 0]ᵀ rad</text>

  <!-- Left panel: Scheme B / Torque PD -->
  <rect x="14" y="46" width="338" height="232" rx="8" fill="#ffffff" stroke="#fecaca" stroke-width="1.4"/>
  <text x="183" y="72" text-anchor="middle" font-size="13" font-weight="700" fill="#b91c1c">方案 B / 力矩 PD（反馈未乘 M）</text>
  <text x="183" y="93" text-anchor="middle" font-size="11.5" fill="#475569">τ = [1.00, 0.00]ᵀ N·m → 经 M⁻¹ 耦合</text>

  <!-- Zero axis at x=180, scale=32 px/(rad/s^2) -->
  <line x1="180" y1="114" x2="180" y2="226" stroke="#475569" stroke-width="1.4"/>
  <text x="180" y="244" text-anchor="middle" font-size="11.5" fill="#64748b">0 rad/s²</text>

  <!-- Joint 1: +2.4 -> width=76.8 -->
  <text x="170" y="148" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">关节 1 加速度</text>
  <rect x="180" y="129" width="77" height="26" rx="4" fill="#dbeafe" stroke="#2563eb" stroke-width="1.4"/>
  <text x="265" y="147" font-size="12" font-weight="700" fill="#1d4ed8">+2.40</text>

  <!-- Joint 2: -2.4 -> left of 180 -->
  <text x="190" y="200" text-anchor="start" font-size="12" font-weight="600" fill="#b91c1c">关节 2 寄生甩动</text>
  <rect x="103" y="181" width="77" height="26" rx="4" fill="#fee2e2" stroke="#dc2626" stroke-width="1.5"/>
  <text x="95" y="199" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">-2.40</text>

  <text x="183" y="266" text-anchor="middle" font-size="11.5" fill="#991b1b">(M⁻¹)₂₁ = -2.4 把关节 1 误差甩给关节 2</text>

  <!-- Right panel: CTC -->
  <rect x="368" y="46" width="338" height="232" rx="8" fill="#ffffff" stroke="#99f6e4" stroke-width="1.4"/>
  <text x="537" y="72" text-anchor="middle" font-size="13" font-weight="700" fill="#0f766e">计算力矩控制 CTC（反馈左乘 M）</text>
  <text x="537" y="93" text-anchor="middle" font-size="11.5" fill="#475569">τ = M u = [0.47, 0.053]ᵀ N·m → 精确解耦</text>

  <!-- Zero axis at x=512, unified scale=32 px/(rad/s^2) -->
  <line x1="512" y1="114" x2="512" y2="226" stroke="#475569" stroke-width="1.4"/>
  <text x="512" y="244" text-anchor="middle" font-size="11.5" fill="#64748b">0 rad/s²</text>

  <!-- Joint 1: +1.0 -> width=32 -->
  <text x="502" y="148" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">关节 1 加速度</text>
  <rect x="512" y="129" width="32" height="26" rx="4" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.5"/>
  <text x="552" y="147" font-size="12" font-weight="700" fill="#0f766e">+1.00 rad/s²</text>

  <!-- Joint 2: 0.0 -->
  <text x="502" y="200" text-anchor="end" font-size="12" font-weight="600" fill="#0f766e">关节 2 加速度</text>
  <rect x="512" y="181" width="7" height="26" rx="3" fill="#0d9488"/>
  <text x="526" y="199" font-size="12" font-weight="700" fill="#0f766e">0.00（完全静止）</text>

  <text x="537" y="266" text-anchor="middle" font-size="11.5" fill="#0f766e">关节 2 出力 0.0533 N·m 精确抵消惯性耦合</text>

  <!-- Bottom takeaway -->
  <text x="360" y="302" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">同比例尺对比：CTC 先在加速度层求 u = Kₚe，再乘 M(q) 生成耦合力矩，切断关节 2 串扰</text>
</svg>
'''
    (OUT_DIR / "ctrl_2r_scheme_b_vs_ctc_coupling.svg").write_text(svg, encoding="utf-8")


def gen_svg_3_ctc_phase() -> None:
    """3. CTC Error Phase Plane: Exact Model vs 12% Mass Underestimation."""
    _, _, _, e1_ex, de1_ex = simulate_2r("ctc", mass_scale=1.0)
    _, _, _, e1_mm, de1_mm = simulate_2r("ctc", mass_scale=0.88)

    px0, px1 = 58.0, 428.0  # e1 in [-0.30, 0.15]
    py0, py1 = 66.0, 276.0  # de1 in [-0.8, 2.2]
    xmin, xmax = -0.30, 0.15
    ymin, ymax = -0.8, 2.2

    def mx(v):
        return px0 + (v - xmin) / (xmax - xmin) * (px1 - px0)

    def my(v):
        return py1 - (v - ymin) / (ymax - ymin) * (py1 - py0)

    x0_line = mx(0.0)
    y0_line = my(0.0)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 340" width="720" height="340" font-family="{FONT_STACK}">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>
  <rect x="0" y="0" width="720" height="340" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="334" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">CTC 误差相平面 (e₁, de₁/dt)：精确模型收敛 vs 惯量低估 12% 残差环</text>

  <!-- Plot canvas -->
  <rect x="14" y="46" width="430" height="278" rx="8" fill="#ffffff" stroke="#ddd6fe" stroke-width="1.2"/>

  <!-- Origin crosshairs -->
  <line x1="{x0_line:.1f}" y1="{py0:.1f}" x2="{x0_line:.1f}" y2="{py1:.1f}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>
  <line x1="{px0:.1f}" y1="{y0_line:.1f}" x2="{px1:.1f}" y2="{y0_line:.1f}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>

  <!-- Axes -->
  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px1 + 8:.1f}" y2="{py1:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>
  <line x1="{px0:.1f}" y1="{py1:.1f}" x2="{px0:.1f}" y2="{py0 - 10:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>

  <!-- Ticks -->
  <text x="{mx(-0.30):.1f}" y="294" text-anchor="middle" font-size="11.5" fill="#475569">-0.30</text>
  <text x="{mx(-0.15):.1f}" y="294" text-anchor="middle" font-size="11.5" fill="#475569">-0.15</text>
  <text x="{mx(0.00):.1f}" y="294" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">0.00</text>
  <text x="{mx(0.15):.1f}" y="294" text-anchor="middle" font-size="11.5" fill="#475569">0.15</text>

  <text x="52" y="{my(-0.5) + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">-0.5</text>
  <text x="52" y="{my(0.0) + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="600" fill="#0f172a">0.0</text>
  <text x="52" y="{my(1.0) + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">1.0</text>
  <text x="52" y="{my(2.0) + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">2.0</text>

  <text x="243" y="314" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">位置误差 e₁ (rad)</text>
  <text x="26" y="171" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b" transform="rotate(-90 26 171)">速度误差 de₁/dt (rad/s)</text>

  <!-- Phase trajectories -->
  <polyline fill="none" stroke="#0d9488" stroke-width="2.5" points="{polyline_str(mx(e1_ex), my(de1_ex), stride=6)}"/>
  <polyline fill="none" stroke="#6d28d9" stroke-width="2.2" stroke-dasharray="6,3" points="{polyline_str(mx(e1_mm), my(de1_mm), stride=6)}"/>

  <!-- Start & Origin markers -->
  <circle cx="{mx(e1_ex[0]):.1f}" cy="{my(de1_ex[0]):.1f}" r="4.5" fill="#2563eb"/>
  <text x="{mx(e1_ex[0]) + 8:.1f}" y="{my(de1_ex[0]) - 6:.1f}" font-size="11.5" font-weight="600" fill="#1d4ed8">初始误差点</text>

  <circle cx="{x0_line:.1f}" cy="{y0_line:.1f}" r="4.5" fill="#0f172a" stroke="#ffffff" stroke-width="1.3"/>
  <text x="{x0_line - 8:.1f}" y="{y0_line + 18:.1f}" text-anchor="end" font-size="11.5" font-weight="600" fill="#0f172a">原点 (0, 0)</text>

  <!-- Right summary card -->
  <rect x="456" y="46" width="250" height="278" rx="8" fill="#ffffff" stroke="#ddd6fe" stroke-width="1.2"/>
  <text x="470" y="72" font-size="13" font-weight="700" fill="#0f172a">模型失配与等效扰动机理</text>

  <line x1="470" y1="102" x2="496" y2="102" stroke="#0d9488" stroke-width="2.5"/>
  <text x="504" y="106" font-size="12" font-weight="700" fill="#0f766e">精确模型（估值 = 真值）</text>
  <text x="504" y="126" font-size="11.5" fill="#475569">相轨线沿直线指数归零</text>

  <line x1="470" y1="160" x2="496" y2="160" stroke="#6d28d9" stroke-width="2.2" stroke-dasharray="5,3"/>
  <text x="504" y="164" font-size="12" font-weight="700" fill="#6d28d9">质量参数低估 12%</text>
  <text x="504" y="184" font-size="11.5" fill="#475569">残差迫使误差留闭合环</text>

  <rect x="468" y="208" width="226" height="98" rx="6" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
  <text x="581" y="234" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">加速度误差 + Kd·速度 + Kp·e = -d</text>
  <text x="581" y="260" text-anchor="middle" font-size="11.5" fill="#334155">常值失配/外力导致稳态偏移</text>
  <text x="581" y="286" text-anchor="middle" font-size="11.8" font-weight="600" fill="#4c1d95">e* = -Kp⁻¹ d₀（需积分或观测器）</text>
</svg>
'''
    (OUT_DIR / "ctrl_ctc_mismatch_phase_plane.svg").write_text(svg, encoding="utf-8")


def gen_svg_4_osc_ellipsoid() -> None:
    """4. OSC 2R right-angle pose + Operational-space inertia Lambda & mobility A ellipses."""
    # Shoulder (0, 0) -> Elbow (0.5, 0) -> TCP (0.5, 0.4), scale = 220 px/m
    sx, sy = 76.0, 246.0
    ex, ey = 186.0, 246.0
    tx, ty = 186.0, 158.0

    # At TCP (186, 158):
    # Mobility A = diag(3.0, 0.6) -> rx=115, ry=23 (5:1 ratio)
    # Inertia Lambda = diag(0.333, 1.667) -> rx=16, ry=80 (1:5 ratio)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 340" width="720" height="340" font-family="{FONT_STACK}">
  <defs>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0d9488"/></marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2563eb"/></marker>
  </defs>
  <rect x="0" y="0" width="720" height="340" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="334" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2R 直角构型 q = [0, π/2]ᵀ：操作空间惯量椭圆 Λ 与机动度椭圆 A</text>

  <!-- Left panel: 2R Arm + Ellipses -->
  <rect x="14" y="46" width="406" height="278" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>

  <!-- World axes from shoulder -->
  <line x1="{sx - 20:.0f}" y1="{sy:.0f}" x2="352" y2="{sy:.0f}" stroke="#cbd5e1" stroke-width="1.1" stroke-dasharray="4,3"/>
  <line x1="{sx:.0f}" y1="{sy + 20:.0f}" x2="{sx:.0f}" y2="70" stroke="#cbd5e1" stroke-width="1.1" stroke-dasharray="4,3"/>
  <text x="358" y="{sy + 4:.0f}" font-size="11.5" fill="#64748b">X</text>
  <text x="{sx:.0f}" y="64" text-anchor="middle" font-size="11.5" fill="#64748b">Y</text>

  <!-- Ellipses centered at TCP (186, 158) -->
  <ellipse cx="{tx:.0f}" cy="{ty:.0f}" rx="115" ry="23" fill="#ccfbf1" fill-opacity="0.60" stroke="#0d9488" stroke-width="2"/>
  <ellipse cx="{tx:.0f}" cy="{ty:.0f}" rx="16" ry="80" fill="#dbeafe" fill-opacity="0.55" stroke="#2563eb" stroke-width="2" stroke-dasharray="5,3"/>

  <!-- 2R Links -->
  <line x1="{sx:.0f}" y1="{sy:.0f}" x2="{ex:.0f}" y2="{ey:.0f}" stroke="#334155" stroke-width="5.5" stroke-linecap="round"/>
  <line x1="{ex:.0f}" y1="{ey:.0f}" x2="{tx:.0f}" y2="{ty:.0f}" stroke="#475569" stroke-width="4.5" stroke-linecap="round"/>
  <circle cx="{sx:.0f}" cy="{sy:.0f}" r="6.5" fill="#0f172a"/>
  <circle cx="{ex:.0f}" cy="{ey:.0f}" r="5.5" fill="#334155" stroke="#ffffff" stroke-width="1.4"/>
  <circle cx="{tx:.0f}" cy="{ty:.0f}" r="5" fill="#0d9488" stroke="#ffffff" stroke-width="1.4"/>

  <!-- Direction arrows at TCP -->
  <line x1="{tx:.0f}" y1="{ty:.0f}" x2="{tx + 111:.0f}" y2="{ty:.0f}" stroke="#0d9488" stroke-width="2.1" marker-end="url(#arr-teal)"/>
  <line x1="{tx:.0f}" y1="{ty:.0f}" x2="{tx:.0f}" y2="{ty - 76:.0f}" stroke="#2563eb" stroke-width="2.1" marker-end="url(#arr-blue)"/>

  <!-- Labels -->
  <text x="80" y="286" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">肩关节 q₁=0</text>
  <text x="196" y="286" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">肘关节 q₂=π/2</text>
  <text x="131" y="236" text-anchor="middle" font-size="11.5" fill="#475569">L₁=0.5 m</text>
  <text x="216" y="210" font-size="11.5" fill="#475569">L₂=0.4 m</text>

  <text x="312" y="152" font-size="12" font-weight="700" fill="#0f766e">Aₓ = 3.0</text>
  <text x="312" y="170" font-size="11.5" fill="#0f766e">轻腕易摆动</text>

  <text x="278" y="84" text-anchor="middle" font-size="12" font-weight="700" fill="#1d4ed8">Λᵧ = 1.667 kg</text>
  <text x="278" y="102" text-anchor="middle" font-size="11.5" fill="#1d4ed8">顶肩轴，沉重 5×</text>

  <!-- Right interpretation card -->
  <rect x="432" y="46" width="274" height="278" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
  <text x="446" y="72" font-size="13" font-weight="700" fill="#0f172a">方向惯量各向异性解读</text>

  <line x1="446" y1="102" x2="472" y2="102" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="5,3"/>
  <text x="480" y="106" font-size="12" font-weight="700" fill="#1d4ed8">等效惯量 Λ = (J M⁻¹ Jᵀ)⁻¹</text>
  <text x="480" y="126" font-size="11.5" fill="#334155">Λₓ = 0.333 kg，Λᵧ = 1.667 kg</text>

  <line x1="446" y1="162" x2="472" y2="162" stroke="#0d9488" stroke-width="2.5"/>
  <text x="480" y="166" font-size="12" font-weight="700" fill="#0f766e">末端机动度 A = J M⁻¹ Jᵀ</text>
  <text x="480" y="186" font-size="11.5" fill="#334155">1 N 净力：X 加速 3.0，Y 仅 0.6</text>

  <rect x="444" y="210" width="250" height="98" rx="6" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.2"/>
  <text x="569" y="236" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">OSC 核心：F = Λ(q) a* + η</text>
  <text x="569" y="262" text-anchor="middle" font-size="11.5" fill="#334155">普通 PD 不乘 Λ，轻轴过冲重轴迟钝</text>
  <text x="569" y="286" text-anchor="middle" font-size="11.5" fill="#1e40af">乘 Λ(q) 后 X 与 Y 获一致带宽</text>
</svg>
'''
    (OUT_DIR / "ctrl_osc_inertia_ellipsoid.svg").write_text(svg, encoding="utf-8")


def gen_svg_5_nullspace_leakage() -> None:
    """5. OSC 1D-X primary task nullspace leakage bar chart."""
    # Scale: 0 to 8 m/s^2 -> x from 142 to 366 (28 px per m/s^2)
    x0 = 142.0
    scale = 28.0
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 314" width="720" height="314" font-family="{FONT_STACK}">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>
  <rect x="0" y="0" width="720" height="314" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="308" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="30" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2R 臂 1D-X 主任务下三种零空间投影的加速度泄漏（τ₀ = [1, 0]ᵀ N·m）</text>

  <!-- Left chart panel -->
  <rect x="14" y="46" width="440" height="252" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>

  <!-- Gridlines -->
  <line x1="{x0 + 2*scale:.1f}" y1="70" x2="{x0 + 2*scale:.1f}" y2="240" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{x0 + 4*scale:.1f}" y1="70" x2="{x0 + 4*scale:.1f}" y2="240" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{x0 + 6*scale:.1f}" y1="70" x2="{x0 + 6*scale:.1f}" y2="240" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{x0 + 8*scale:.1f}" y1="70" x2="{x0 + 8*scale:.1f}" y2="240" stroke="#f1f5f9" stroke-width="1"/>

  <!-- Axes -->
  <line x1="{x0:.1f}" y1="70" x2="{x0:.1f}" y2="240" stroke="#334155" stroke-width="1.4"/>
  <line x1="{x0:.1f}" y1="240" x2="{x0 + 8*scale + 24:.1f}" y2="240" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>

  <!-- X ticks -->
  <text x="{x0:.1f}" y="259" text-anchor="middle" font-size="11.5" fill="#475569">0</text>
  <text x="{x0 + 2*scale:.1f}" y="259" text-anchor="middle" font-size="11.5" fill="#475569">2</text>
  <text x="{x0 + 4*scale:.1f}" y="259" text-anchor="middle" font-size="11.5" fill="#475569">4</text>
  <text x="{x0 + 6*scale:.1f}" y="259" text-anchor="middle" font-size="11.5" fill="#475569">6</text>
  <text x="{x0 + 8*scale:.1f}" y="259" text-anchor="middle" font-size="11.5" fill="#475569">8</text>
  <text x="266" y="282" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">主任务 X 向加速度泄漏 Jₓ M⁻¹ τnull (m/s²)</text>

  <!-- Bar 1: Forgot transpose +7.50 -->
  <text x="134" y="104" text-anchor="end" font-size="12" font-weight="700" fill="#b45309">漏写转置 N τ₀</text>
  <rect x="{x0:.1f}" y="84" width="{7.5*scale:.1f}" height="28" rx="4" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
  <text x="{x0 + 7.5*scale + 7:.1f}" y="103" font-size="12" font-weight="700" fill="#b45309">+7.50 m/s²</text>

  <!-- Bar 2: Kinematic pinv +3.75 -->
  <text x="134" y="160" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">运动学伪逆 Nₖᵀ τ₀</text>
  <rect x="{x0:.1f}" y="140" width="{3.75*scale:.1f}" height="28" rx="4" fill="#fee2e2" stroke="#dc2626" stroke-width="1.5"/>
  <text x="{x0 + 3.75*scale + 7:.1f}" y="159" font-size="12" font-weight="700" fill="#dc2626">+3.75 m/s²</text>

  <!-- Bar 3: Dynamically consistent 0.00 -->
  <text x="134" y="216" text-anchor="end" font-size="12" font-weight="700" fill="#0f766e">动态一致 Nᵀ τ₀</text>
  <rect x="{x0:.1f}" y="196" width="7" height="28" rx="3" fill="#0d9488"/>
  <text x="{x0 + 15:.1f}" y="215" font-size="12" font-weight="700" fill="#0f766e">0.00 m/s²（严格零泄漏）</text>

  <!-- Right math verification card -->
  <rect x="466" y="46" width="240" height="252" rx="8" fill="#ffffff" stroke="#99f6e4" stroke-width="1.2"/>
  <text x="480" y="72" font-size="13" font-weight="700" fill="#0f172a">动态一致零空间判据</text>

  <rect x="478" y="88" width="216" height="58" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.2"/>
  <text x="586" y="112" text-anchor="middle" font-size="13" font-weight="700" fill="#0f766e">J M⁻¹ Nᵀ = 0</text>
  <text x="586" y="134" text-anchor="middle" font-size="11.5" fill="#115e59">N = I − J# J（J# 为动态一致逆）</text>

  <text x="480" y="176" font-size="12" font-weight="700" fill="#b91c1c">1. 为何不能用运动学伪逆？</text>
  <text x="480" y="196" font-size="11.5" fill="#475569">只保速度正交，经 M⁻¹ 仍漏出</text>

  <text x="480" y="228" font-size="12" font-weight="700" fill="#b45309">2. 为何绝不能漏写转置 Nᵀ？</text>
  <text x="480" y="248" font-size="11.5" fill="#475569">欧氏内积下 N ≠ Nᵀ，漏转置更糟</text>

  <text x="480" y="280" font-size="12" font-weight="700" fill="#0f766e">正确公式：τ = Jᵀ F + Nᵀ τ₀</text>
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
