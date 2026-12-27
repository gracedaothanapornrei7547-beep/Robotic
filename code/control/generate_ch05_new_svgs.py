"""Generate 720px white-background SVGs for new Chapter 5 articles (VMC & iLQR)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from scipy.optimize import minimize

FONT_STACK = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', sans-serif"
OUT_DIR = Path("docs/assets/figures")


def _polyline(xs: np.ndarray, ys: np.ndarray, stride: int = 1) -> str:
    pts = [f"{xs[i]:.1f},{ys[i]:.1f}" for i in range(0, len(xs), stride)]
    if (len(xs) - 1) % stride != 0:
        pts.append(f"{xs[-1]:.1f},{ys[-1]:.1f}")
    return " ".join(pts)


def gen_vmc_svg_1() -> None:
    """vmc_torso_grasp_friction_cone.svg: WLS+Clamp vs Constrained Grasp QP on 4-leg 3D stance."""
    feet = np.array(
        [
            [0.20, 0.15, -0.25],
            [0.20, -0.15, -0.25],
            [-0.20, 0.15, -0.25],
            [-0.20, -0.15, -0.25],
        ]
    )

    def skew(p: np.ndarray) -> np.ndarray:
        return np.array([[0, -p[2], p[1]], [p[2], 0, -p[0]], [-p[1], p[0], 0]], dtype=float)

    G = np.hstack([np.vstack([np.eye(3), skew(p)]) for p in feet])
    w_des = np.array([40.0, 0.0, 120.0, 16.0, 0.0, 0.0])
    mu = 0.45

    f_min = G.T @ np.linalg.solve(G @ G.T, w_des)
    f_min_4 = f_min.reshape(4, 3)

    f_clamp = f_min_4.copy()
    f_clamp[:, 2] = np.clip(f_clamp[:, 2], 0.0, 200.0)
    f_clamp[:, 0] = np.clip(f_clamp[:, 0], -mu * f_clamp[:, 2], mu * f_clamp[:, 2])
    f_clamp[:, 1] = np.clip(f_clamp[:, 1], -mu * f_clamp[:, 2], mu * f_clamp[:, 2])
    w_clamp = G @ f_clamp.ravel()

    W = np.diag([1.0, 1.0, 1.0, 10.0, 10.0, 10.0])
    cons = []
    for i in range(4):
        k = 3 * i
        cons += [
            {"type": "ineq", "fun": lambda f, k=k: f[k + 2]},
            {"type": "ineq", "fun": lambda f, k=k: 200.0 - f[k + 2]},
            {"type": "ineq", "fun": lambda f, k=k: mu * f[k + 2] - f[k]},
            {"type": "ineq", "fun": lambda f, k=k: mu * f[k + 2] + f[k]},
            {"type": "ineq", "fun": lambda f, k=k: mu * f[k + 2] - f[k + 1]},
            {"type": "ineq", "fun": lambda f, k=k: mu * f[k + 2] + f[k + 1]},
        ]
    res = minimize(
        lambda f: 0.5 * (G @ f - w_des) @ W @ (G @ f - w_des) + 0.5 * 1e-6 * (f @ f),
        f_clamp.ravel(),
        constraints=cons,
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    f_qp = res.x.reshape(4, 3)
    w_qp = G @ res.x

    # Left panel: f_z distribution across FL, FR, RL, RR (Unconstrained vs Constrained QP)
    # y_zero at 245, scale 1.8 px/N (range -20 to +90 N)
    y0 = 230.0
    sc = 1.35
    legs = ["FL", "FR", "RL", "RR"]
    xs_grp = [80.0, 152.0, 224.0, 296.0]

    bars = []
    for idx, name in enumerate(legs):
        xc = xs_grp[idx]
        fz_u = f_min_4[idx, 2]
        fz_q = f_qp[idx, 2]
        # Unconstrained bar (left, width 22)
        if fz_u >= 0:
            hu = fz_u * sc
            bars.append(f'<rect x="{xc - 24:.1f}" y="{y0 - hu:.1f}" width="21" height="{hu:.1f}" rx="3" fill="#dbeafe" stroke="#2563eb" stroke-width="1.3"/>')
            bars.append(f'<text x="{xc - 13.5:.1f}" y="{y0 - hu - 5:.1f}" text-anchor="middle" font-size="11.5" fill="#1d4ed8">{fz_u:.1f}</text>')
        else:
            hu = abs(fz_u) * sc
            bars.append(f'<rect x="{xc - 24:.1f}" y="{y0:.1f}" width="21" height="{hu:.1f}" rx="3" fill="#fee2e2" stroke="#dc2626" stroke-width="1.4"/>')
            bars.append(f'<text x="{xc - 13.5:.1f}" y="{y0 + hu + 14:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#dc2626">{fz_u:.1f}</text>')

        # QP bar (right, width 22)
        hq = max(3.0, fz_q * sc)
        bars.append(f'<rect x="{xc + 3:.1f}" y="{y0 - hq:.1f}" width="21" height="{hq:.1f}" rx="3" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.4"/>')
        lbl_y = y0 - hq - 5 if fz_q > 1.0 else y0 - 8
        fz_q_str = "0.0" if abs(fz_q) < 0.05 else f"{fz_q:.1f}"
        bars.append(f'<text x="{xc + 13.5:.1f}" y="{lbl_y:.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f766e">{fz_q_str}</text>')
        bars.append(f'<text x="{xc:.1f}" y="278" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{name}</text>')

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 338" width="720" height="338" font-family="{FONT_STACK}">
  <rect x="0" y="0" width="720" height="338" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="332" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="29" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">Grasp 足力分配对比：最小二乘裁剪失真 vs 摩擦棱锥约束 QP（w_d=[40,0,120,16,0,0]）</text>

  <!-- Left panel -->
  <rect x="14" y="44" width="338" height="278" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="183" y="66" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">四足法向反力 fz 分配 (N，单边约束 fz >= 0)</text>

  <!-- Legend -->
  <rect x="32" y="76" width="12" height="12" rx="2" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>
  <text x="48" y="87" font-size="11.5" fill="#1d4ed8">无约束最小范数</text>
  <rect x="158" y="76" width="12" height="12" rx="2" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.2"/>
  <text x="174" y="87" font-size="11.5" fill="#0f766e">约束 Grasp QP</text>

  <!-- Zero line & grid -->
  <line x1="42" y1="{y0 - 40*sc:.1f}" x2="334" y2="{y0 - 40*sc:.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="42" y1="{y0 - 80*sc:.1f}" x2="334" y2="{y0 - 80*sc:.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="42" y1="{y0:.1f}" x2="334" y2="{y0:.1f}" stroke="#334155" stroke-width="1.4"/>
  <text x="36" y="{y0 + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">0</text>
  <text x="36" y="{y0 - 40*sc + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">40</text>
  <text x="36" y="{y0 - 80*sc + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">80</text>

  {"".join(bars)}

  <text x="183" y="304" text-anchor="middle" font-size="11.5" fill="#dc2626">FR 无约束拉力 -9.2 N 被 QP 自动置 0 并重分配给左腿</text>

  <!-- Right panel: Wrench tracking comparison -->
  <rect x="368" y="44" width="338" height="278" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="537" y="66" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">机身广义力复现精度（μ=0.45 摩擦棱锥）</text>

  <!-- Comparison card 1: Post-clamp -->
  <rect x="382" y="84" width="310" height="100" rx="6" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.3"/>
  <text x="394" y="106" font-size="12" font-weight="700" fill="#b91c1c">方案 A：无约束解后置硬裁剪</text>
  <text x="394" y="128" font-size="11.5" fill="#334155">实际 Fx = {w_clamp[0]:.2f} N（目标 40.0 N，欠冲 {w_clamp[0]-40:.1f} N）</text>
  <text x="394" y="149" font-size="11.5" fill="#334155">实际 Fz = {w_clamp[2]:.2f} N（目标 120.0 N，超抬 +{w_clamp[2]-120:.1f} N）</text>
  <text x="394" y="170" font-size="11.5" font-weight="600" fill="#b91c1c">寄生俯仰/偏航力矩 = [{w_clamp[4]:.2f}, {w_clamp[5]:.2f}] N·m</text>

  <!-- Comparison card 2: Constrained QP -->
  <rect x="382" y="198" width="310" height="108" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.3"/>
  <text x="394" y="220" font-size="12" font-weight="700" fill="#0f766e">方案 B：可行域内约束 Grasp QP</text>
  <text x="394" y="242" font-size="11.5" fill="#334155">实际 Fx = {w_qp[0]:.2f} N，Fz = {w_qp[2]:.2f} N，Mx = {w_qp[3]:.2f} N·m</text>
  <text x="394" y="263" font-size="11.5" fill="#334155">FL/RL/RR 在摩擦锥内协同分担前向推力</text>
  <text x="394" y="284" font-size="11.5" font-weight="700" fill="#0f766e">6D 合力矩残差 ||Af - w_d|| = {np.linalg.norm(w_qp - w_des):.5f}</text>
</svg>
'''
    (OUT_DIR / "vmc_torso_grasp_friction_cone.svg").write_text(svg, encoding="utf-8")


def gen_vmc_svg_2() -> None:
    """vmc_leg_jacobian_and_aerial_limit.svg: Leg VMC sign convention & aerial phase rank limit."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 318" width="720" height="318" font-family="{FONT_STACK}">
  <defs>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0d9488"/></marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#dc2626"/></marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#d97706"/></marker>
  </defs>
  <rect x="0" y="0" width="720" height="318" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="312" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="29" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">单腿 VMC 作用力—反作用力符号约定与纯 VMC 腾空欠驱动边界</text>

  <!-- Left panel: 2-link leg virtual spring-damper -->
  <rect x="14" y="44" width="338" height="260" rx="8" fill="#ffffff" stroke="#99f6e4" stroke-width="1.3"/>
  <text x="183" y="66" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">2R 腿虚功映射：踩地力 f_foot vs 地面反力 f_grf</text>

  <!-- Torque formula box (placed before leg joints, clear of knee) -->
  <rect x="22" y="132" width="108" height="62" rx="5" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.1"/>
  <text x="76" y="152" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f766e">τ = Jᵀ f_foot</text>
  <text x="76" y="170" text-anchor="middle" font-size="11.5" fill="#115e59">= -Jᵀ f_grf</text>
  <text x="76" y="187" text-anchor="middle" font-size="11.5" fill="#334155">[-2.17, -3.08]ᵀ</text>

  <!-- Hip at (195, 110), Knee at (146, 170), Foot at (195, 232) -->
  <rect x="148" y="88" width="94" height="22" rx="4" fill="#e2e8f0" stroke="#475569" stroke-width="1.4"/>
  <text x="195" y="103" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f172a">髋关节基座</text>

  <line x1="195" y1="110" x2="146" y2="170" stroke="#334155" stroke-width="5" stroke-linecap="round"/>
  <line x1="146" y1="170" x2="195" y2="232" stroke="#475569" stroke-width="4.5" stroke-linecap="round"/>
  <circle cx="195" cy="110" r="5" fill="#0f172a"/>
  <circle cx="146" cy="170" r="5" fill="#334155" stroke="#ffffff" stroke-width="1.2"/>
  <circle cx="195" cy="232" r="5.5" fill="#0d9488"/>

  <!-- Ground line -->
  <line x1="80" y1="238" x2="310" y2="238" stroke="#64748b" stroke-width="2"/>
  <!-- Force arrows at foot -->
  <line x1="195" y1="232" x2="195" y2="172" stroke="#0d9488" stroke-width="2.4" marker-end="url(#arr-teal)"/>
  <text x="206" y="186" font-size="11.5" font-weight="700" fill="#0f766e">f_grf = [5, 16]ᵀ N</text>
  <text x="206" y="203" font-size="11.5" fill="#475569">地面对足端反作用力</text>

  <line x1="195" y1="238" x2="195" y2="282" stroke="#dc2626" stroke-width="2.2" marker-end="url(#arr-red)"/>
  <text x="206" y="274" font-size="11.5" font-weight="700" fill="#dc2626">f_foot = -f_grf</text>

  <!-- Right panel: Why pure VMC hits a wall -->
  <rect x="368" y="44" width="338" height="260" rx="8" fill="#ffffff" stroke="#fde68a" stroke-width="1.3"/>
  <text x="537" y="66" text-anchor="middle" font-size="12.5" font-weight="700" fill="#b45309">为何纯 VMC 必须升级到 Convex MPC</text>

  <!-- Case 1: Full stance -->
  <rect x="382" y="84" width="310" height="62" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.2"/>
  <text x="394" y="105" font-size="12" font-weight="700" fill="#0f766e">四足支撑（rank(A) = 6，满可控）</text>
  <text x="394" y="125" font-size="11.5" fill="#334155">12 维足力可张成 6D 机身力矩，瞬时可解</text>

  <!-- Case 2: Single leg / line contact -->
  <rect x="382" y="158" width="310" height="62" rx="6" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.2"/>
  <text x="394" y="179" font-size="12" font-weight="700" fill="#b45309">单足/对角线瞬间（rank(A) = 3 或 5 &lt; 6）</text>
  <text x="394" y="199" font-size="11.5" fill="#334155">绕支撑线翻滚失控，瞬时投影无法阻止倾倒</text>

  <!-- Case 3: Aerial / jumping -->
  <rect x="382" y="232" width="310" height="60" rx="6" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.2"/>
  <text x="394" y="253" font-size="12" font-weight="700" fill="#b91c1c">腾空相 / 起跳前瞻（rank(A) = 0）</text>
  <text x="394" y="273" font-size="11.5" fill="#334155">无时域预见性：须在触地时提前蓄积角动量</text>
</svg>
'''
    (OUT_DIR / "vmc_leg_jacobian_and_aerial_limit.svg").write_text(svg, encoding="utf-8")


def gen_ilqr_svg_1() -> None:
    """ilqr_backward_forward_pass.svg: iLQR/DDP Bellman backward pass & Armijo line search rollout."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 332" width="720" height="332" font-family="{FONT_STACK}">
  <defs>
    <marker id="arr-indigo" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#6d28d9"/></marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0d9488"/></marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#d97706"/></marker>
  </defs>
  <rect x="0" y="0" width="720" height="332" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="326" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="29" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">iLQR / DDP 双向迭代架构：Bellman 后向传播与 Armijo 线搜索前向推演</text>

  <!-- Top row: Backward Pass (k = N -> 0) -->
  <rect x="16" y="46" width="688" height="126" rx="8" fill="#ffffff" stroke="#ddd6fe" stroke-width="1.3"/>
  <text x="30" y="68" font-size="12.5" font-weight="700" fill="#6d28d9">1. 后向传播（k = N-1 递推至 0）：沿名义轨线求局部二阶 Q 函数</text>

  <rect x="500" y="80" width="188" height="78" rx="6" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
  <text x="594" y="102" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">终端边界 k = N</text>
  <text x="594" y="122" text-anchor="middle" font-size="11.5" fill="#334155">Vx = Φx(x_N)</text>
  <text x="594" y="142" text-anchor="middle" font-size="11.5" fill="#334155">Vxx = Φxx(x_N)</text>

  <rect x="256" y="80" width="212" height="78" rx="6" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
  <text x="362" y="102" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">展开 Q + LM 正则化</text>
  <text x="362" y="122" text-anchor="middle" font-size="11.5" fill="#334155">Quu_reg = luu + Bᵀ(Vxx+μI)B</text>
  <text x="362" y="142" text-anchor="middle" font-size="11.5" fill="#b45309">DDP 另含 Vx·fxx / fux / fuu</text>

  <rect x="28" y="80" width="196" height="78" rx="6" fill="#f5f3ff" stroke="#a78bfa" stroke-width="1.3"/>
  <text x="126" y="102" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">提取局部最优增益</text>
  <text x="126" y="122" text-anchor="middle" font-size="11.5" fill="#0f172a">k_k = -Quu_reg⁻¹ Qu</text>
  <text x="126" y="142" text-anchor="middle" font-size="11.5" fill="#0f172a">K_k = -Quu_reg⁻¹ Qux</text>

  <line x1="500" y1="119" x2="472" y2="119" stroke="#6d28d9" stroke-width="2" marker-end="url(#arr-indigo)"/>
  <line x1="256" y1="119" x2="228" y2="119" stroke="#6d28d9" stroke-width="2" marker-end="url(#arr-indigo)"/>

  <!-- Bottom row: Forward Rollout (k = 0 -> N) -->
  <rect x="16" y="188" width="688" height="128" rx="8" fill="#ffffff" stroke="#99f6e4" stroke-width="1.3"/>
  <text x="30" y="210" font-size="12.5" font-weight="700" fill="#0f766e">2. 前向非线性推演（k = 0 递推至 N-1）：始终保证新轨线动力学严格可行</text>

  <rect x="28" y="222" width="210" height="80" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.2"/>
  <text x="133" y="244" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">反馈修正控制律</text>
  <text x="133" y="264" text-anchor="middle" font-size="11.5" fill="#0f172a">u = u_bar + α k_k + K_k δx</text>
  <text x="133" y="284" text-anchor="middle" font-size="11.5" fill="#475569">闭环纠偏防线性漂移</text>

  <rect x="268" y="222" width="204" height="80" rx="6" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.2"/>
  <text x="370" y="244" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">真实非线性积分</text>
  <text x="370" y="264" text-anchor="middle" font-size="11.5" fill="#0f172a">x_{{k+1}} = f(x_k, u_k)</text>
  <text x="370" y="284" text-anchor="middle" font-size="11.5" fill="#475569">单重打靶零缺陷</text>

  <rect x="502" y="222" width="186" height="80" rx="6" fill="#fffbeb" stroke="#fcd34d" stroke-width="1.2"/>
  <text x="595" y="244" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">Armijo 接受判据</text>
  <text x="595" y="264" text-anchor="middle" font-size="11.5" fill="#334155">ΔJ &lt;= c₁ (α ΔV₁ + α² ΔV₂)</text>
  <text x="595" y="284" text-anchor="middle" font-size="11.5" fill="#b45309">未过则缩 α 或增大 μ</text>

  <line x1="238" y1="262" x2="264" y2="262" stroke="#0d9488" stroke-width="2" marker-end="url(#arr-teal)"/>
  <line x1="472" y1="262" x2="498" y2="262" stroke="#d97706" stroke-width="2" marker-end="url(#arr-amber)"/>
</svg>
'''
    (OUT_DIR / "ilqr_backward_forward_pass.svg").write_text(svg, encoding="utf-8")


def gen_ilqr_svg_2() -> None:
    """ilqr_pendulum_swingup_convergence.svg: Pendulum iLQR cost convergence & swing-up trajectory."""
    m_p, l_p, g_p, dt, N = 1.0, 1.0, 9.81, 0.05, 50
    I_p = m_p * l_p**2

    def pend_step(x: np.ndarray, u: float) -> np.ndarray:
        th, om = float(x[0]), float(x[1])
        acc = (u - m_p * g_p * l_p * np.sin(th)) / I_p
        return np.array([th + dt * om + 0.5 * dt**2 * acc, om + dt * acc])

    def pend_jac(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        th = float(x[0])
        c = -(m_p * g_p * l_p / I_p) * np.cos(th)
        return np.array([[1.0 + 0.5 * dt**2 * c, dt], [dt * c, 1.0]]), np.array([[0.5 * dt**2 / I_p], [dt / I_p]])

    x_goal = np.array([np.pi, 0.0])
    Q = np.diag([2.0, 0.2])
    Qf = np.diag([80.0, 8.0])
    R = np.array([[0.05]])

    def eval_cost(xs: np.ndarray, us: np.ndarray) -> float:
        dx = xs[:-1] - x_goal
        dxf = xs[-1] - x_goal
        return float(
            0.5 * np.sum(np.einsum("ki,ij,kj->k", dx, Q, dx))
            + 0.5 * float(R[0, 0]) * np.sum(us**2)
            + 0.5 * (dxf @ Qf @ dxf)
        )

    x_init = np.array([0.0, 0.0])
    us = np.zeros((N, 1))
    xs = np.zeros((N + 1, 2))
    xs[0] = x_init
    for k in range(N):
        xs[k + 1] = pend_step(xs[k], 0.0)
    J_cur = eval_cost(xs, us)

    cost_hist = [J_cur]
    trajs = [xs[:, 0].copy()]
    for it in range(10):
        Vx = Qf @ (xs[-1] - x_goal)
        Vxx = Qf.copy()
        ks_p = np.zeros((N, 1))
        Ks_p = np.zeros((N, 1, 2))
        for k in range(N - 1, -1, -1):
            A, B = pend_jac(xs[k])
            lx = Q @ (xs[k] - x_goal)
            lu = R @ us[k]
            Qx = lx + A.T @ Vx
            Qu = lu + B.T @ Vx
            Qxx = Q + A.T @ Vxx @ A
            Qux = B.T @ Vxx @ A
            Quu = R + B.T @ Vxx @ B + 1e-4 * np.eye(1)
            kk = -np.linalg.solve(Quu, Qu)
            Kk = -np.linalg.solve(Quu, Qux)
            ks_p[k], Ks_p[k] = kk, Kk
            Vx = Qx + Kk.T @ Quu @ kk + Kk.T @ Qu + Qux.T @ kk
            Vxx = 0.5 * (Qxx + Kk.T @ Quu @ Kk + Kk.T @ Qux + Qux.T @ Kk + (Qxx + Kk.T @ Quu @ Kk + Kk.T @ Qux + Qux.T @ Kk).T)
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625):
            xs_try = np.zeros_like(xs)
            us_try = np.zeros_like(us)
            xs_try[0] = x_init
            for k in range(N):
                us_try[k] = us[k] + alpha * ks_p[k] + Ks_p[k] @ (xs_try[k] - xs[k])
                xs_try[k + 1] = pend_step(xs_try[k], float(us_try[k, 0]))
            J_try = eval_cost(xs_try, us_try)
            if J_try < J_cur:
                xs, us, J_cur = xs_try, us_try, J_try
                break
        cost_hist.append(J_cur)
        if it in (0, 2, 5):
            trajs.append(xs[:, 0].copy())

    # Left panel: Pendulum swing-up angle theta(t) vs time (0..2.5 s)
    ts = np.arange(N + 1) * dt
    lx0, lx1 = 56.0, 336.0
    ly0, ly1 = 70.0, 266.0  # theta in [-0.5, 4.5]
    tmin, tmax = 0.0, 2.5
    thmin, thmax = -0.5, 4.5

    def mlx(t):
        return lx0 + (t - tmin) / (tmax - tmin) * (lx1 - lx0)

    def mly(th):
        return ly1 - (th - thmin) / (thmax - thmin) * (ly1 - ly0)

    # Right panel: Total cost J vs iteration (0..8)
    rx0, rx1 = 418.0, 692.0
    ry0, ry1 = 70.0, 266.0  # J in [0, 950]
    jmin, jmax = 0.0, 950.0
    iters = np.arange(9)

    def mrx(it):
        return rx0 + (it / 8.0) * (rx1 - rx0)

    def mry(jv):
        return ry1 - (jv - jmin) / (jmax - jmin) * (ry1 - ry0)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 332" width="720" height="332" font-family="{FONT_STACK}">
  <defs>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>
  <rect x="0" y="0" width="720" height="332" fill="#ffffff"/>
  <rect x="3" y="3" width="714" height="326" rx="10" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
  <text x="360" y="29" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">非线性单摆摆起 iLQR 数值实验：摆角轨迹演化与总代价单调下降</text>

  <!-- Left panel: Angle trajectory -->
  <rect x="14" y="44" width="338" height="274" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="183" y="64" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">摆角轨迹演化 θ(t)（目标 θ* = π ≈ 3.14 rad）</text>

  <line x1="{lx0:.1f}" y1="{mly(np.pi):.1f}" x2="{lx1:.1f}" y2="{mly(np.pi):.1f}" stroke="#0f172a" stroke-width="1.3" stroke-dasharray="5,3"/>
  <text x="{lx0 + 6:.1f}" y="{mly(np.pi) - 6:.1f}" font-size="11.5" font-weight="600" fill="#0f172a">目标 π</text>
  <line x1="{lx0:.1f}" y1="{mly(0.0):.1f}" x2="{lx1:.1f}" y2="{mly(0.0):.1f}" stroke="#e2e8f0" stroke-width="1"/>

  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1 + 6:.1f}" y2="{ly1:.1f}" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx0:.1f}" y2="{ly0 - 8:.1f}" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>

  <polyline fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="3,3" points="{_polyline(mlx(ts), mly(trajs[0]))}"/>
  <polyline fill="none" stroke="#d97706" stroke-width="1.9" points="{_polyline(mlx(ts), mly(trajs[1]))}"/>
  <polyline fill="none" stroke="#2563eb" stroke-width="2.0" points="{_polyline(mlx(ts), mly(trajs[2]))}"/>
  <polyline fill="none" stroke="#0d9488" stroke-width="2.5" points="{_polyline(mlx(ts), mly(trajs[3]))}"/>

  <text x="{mlx(0):.1f}" y="284" text-anchor="middle" font-size="11.5" fill="#475569">0.0</text>
  <text x="{mlx(1.25):.1f}" y="284" text-anchor="middle" font-size="11.5" fill="#475569">1.25</text>
  <text x="{mlx(2.5):.1f}" y="284" text-anchor="middle" font-size="11.5" fill="#475569">2.5 s</text>
  <text x="50" y="{mly(0):.1f}" text-anchor="end" font-size="11.5" fill="#475569">0</text>
  <text x="50" y="{mly(3.14):.1f}" text-anchor="end" font-size="11.5" fill="#475569">π</text>

  <text x="64" y="305" font-size="11.5" fill="#d97706">第1轮</text>
  <text x="128" y="305" font-size="11.5" fill="#2563eb">第3轮</text>
  <text x="192" y="305" font-size="11.5" font-weight="700" fill="#0f766e">第6轮收敛(3.138)</text>

  <!-- Right panel: Cost curve -->
  <rect x="368" y="44" width="338" height="274" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>
  <text x="537" y="64" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">Armijo 线搜索总代价收敛 J(iter)</text>

  <line x1="{rx0:.1f}" y1="{mry(400):.1f}" x2="{rx1:.1f}" y2="{mry(400):.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{rx0:.1f}" y1="{mry(800):.1f}" x2="{rx1:.1f}" y2="{mry(800):.1f}" stroke="#f1f5f9" stroke-width="1"/>
  <line x1="{rx0:.1f}" y1="{ry1:.1f}" x2="{rx1 + 6:.1f}" y2="{ry1:.1f}" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>
  <line x1="{rx0:.1f}" y1="{ry1:.1f}" x2="{rx0:.1f}" y2="{ry0 - 8:.1f}" stroke="#334155" stroke-width="1.3" marker-end="url(#arr-dark)"/>

  <polyline fill="none" stroke="#6d28d9" stroke-width="2.4" points="{_polyline(mrx(iters), mry(np.array(cost_hist[:9])))}"/>
  {"".join(f'<circle cx="{mrx(i):.1f}" cy="{mry(cost_hist[i]):.1f}" r="3.6" fill="#6d28d9"/>' for i in range(9))}

  <text x="{mrx(0) + 8:.1f}" y="{mry(cost_hist[0]) + 4:.1f}" font-size="11.5" font-weight="700" fill="#6d28d9">J₀ = {cost_hist[0]:.1f}</text>
  <text x="{mrx(4) + 10:.1f}" y="{mry(cost_hist[4]) - 10:.1f}" font-size="11.5" font-weight="700" fill="#0f766e">5 步收敛至 {cost_hist[5]:.1f}</text>

  <text x="{mrx(0):.1f}" y="284" text-anchor="middle" font-size="11.5" fill="#475569">0</text>
  <text x="{mrx(4):.1f}" y="284" text-anchor="middle" font-size="11.5" fill="#475569">4</text>
  <text x="{mrx(8):.1f}" y="284" text-anchor="middle" font-size="11.5" fill="#475569">8 轮</text>
  <text x="412" y="{mry(0) + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">0</text>
  <text x="412" y="{mry(400) + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">400</text>
  <text x="412" y="{mry(800) + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">800</text>

  <text x="537" y="305" text-anchor="middle" font-size="11.5" fill="#334155">二次 Gauss-Newton 局部收敛，第 5 步后进入平台</text>
</svg>
'''
    (OUT_DIR / "ilqr_pendulum_swingup_convergence.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gen_vmc_svg_1()
    gen_vmc_svg_2()
    gen_ilqr_svg_1()
    gen_ilqr_svg_2()
    print("Generated 4 new Chapter 5 SVGs.")
