"""生成前四批核心专题补充矢量图（Part 2：SVG 6–10）。

输出目录: docs/assets/figures/
6. crba_vs_aba_tree_dynamics.svg         — CRBA 子树复合惯量汇聚 vs ABA 三扫铰接惯量及 O(n^3) vs O(n) 复杂度曲线
7. gn_vs_lm_optimization_paths.svg       — 弯曲峡谷等值线上 GD/GN/LM 收敛路径及 LM 阻尼插值轨迹 Δx(λ)
8. ekf_midpoint_and_observability.svg    — 2D EKF 中点法积分与先验方差影响 + [p_y, ψ, b_d] 可观测抛物线畸变
9. consistency_joseph_and_wrap.svg       — 2D 一致/过度自信椭圆与 NIS 尖峰 + Joseph 公式 vs 简化式抛物线定量对照
10. factor_graph_springs_and_mahony.svg  — 3节点 1D 因子图弹性平差分布 + Mahony 互补频域响应与叉乘纠偏
"""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent.parent
FIG_DIR = ROOT_DIR / "docs" / "assets" / "figures"

FONT_FAMILY = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"


def _defs_markers() -> str:
    markers = [
        ("arrow-gray", "#64748b"),
        ("arrow-blue", "#2563eb"),
        ("arrow-teal", "#0d9488"),
        ("arrow-red", "#dc2626"),
        ("arrow-amber", "#d97706"),
        ("arrow-dark", "#1e293b"),
        ("arrow-purple", "#7c3aed"),
    ]
    out = ["  <defs>"]
    for mid, color in markers:
        out.append(
            f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
            f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{color}"/></marker>'
        )
    out.append("  </defs>")
    return "\n".join(out)


def _svg_header(width: int = 880, height: int = 415) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        f'  <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="12" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <line x1="440" y1="22" x2="440" y2="393" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
    ]


def _svg_header_920() -> list[str]:
    return [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" '
        f'width="920" height="440" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        '  <rect x="4" y="4" width="912" height="432" rx="12" '
        'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
    ]


# ---------------------------------------------------------------------------
# 6. crba_vs_aba_tree_dynamics.svg
# ---------------------------------------------------------------------------
def build_crba_vs_aba_svg() -> str:
    parts = _svg_header_920()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. CRBA 复合刚体 vs ABA 三趟递推</text>')

    # 上子图: CRBA
    parts.append('  <rect x="20" y="54" width="422" height="148" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="34" y="76" font-size="12" font-weight="700" fill="#1e40af">CRBA：锁定末端→组装 M(q)→O(n³) 求解 q̈</text>')

    nodes = [(78, 138, "基座"), (178, 138, "杆1"), (278, 138, "杆2"), (378, 138, "末端3")]
    for i in range(len(nodes) - 1):
        parts.append(f'  <line x1="{nodes[i][0]:.1f}" y1="{nodes[i][1]:.1f}" x2="{nodes[i+1][0]:.1f}" y2="{nodes[i+1][1]:.1f}" stroke="#94a3b8" stroke-width="3.2"/>')
    parts.append('  <path d="M 374 108 Q 328 86 282 108" fill="none" stroke="#2563eb" stroke-width="2.0" marker-end="url(#arrow-blue)"/>')
    parts.append('  <path d="M 274 108 Q 228 86 182 108" fill="none" stroke="#2563eb" stroke-width="2.0" marker-end="url(#arrow-blue)"/>')
    parts.append('  <path d="M 174 108 Q 128 86 82 108" fill="none" stroke="#2563eb" stroke-width="2.0" marker-end="url(#arrow-blue)"/>')
    for x, y, lbl in nodes:
        parts.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="21" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>')
        parts.append(f'  <text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">{lbl}</text>')
    parts.append('  <text x="231" y="182" text-anchor="middle" font-size="12" fill="#475569">显式输出 M(q)，适配 WBC / OSC 约束</text>')

    # 下子图: ABA
    parts.append('  <rect x="20" y="214" width="422" height="148" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="34" y="236" font-size="12" font-weight="700" fill="#0f766e">ABA：消元自由关节→铰接惯量 Iᴬ→O(n) 求 q̈</text>')

    parts.append('  <rect x="34" y="254" width="118" height="54" rx="6" fill="#f1f5f9" stroke="#64748b" stroke-width="1.3"/>')
    parts.append('  <text x="93" y="276" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">Pass 1 根→叶</text>')
    parts.append('  <text x="93" y="296" text-anchor="middle" font-size="12" fill="#475569">vᵢ, cᵢ 运动学</text>')

    parts.append('  <line x1="154" y1="281" x2="170" y2="281" stroke="#475569" stroke-width="1.6" marker-end="url(#arrow-dark)"/>')
    parts.append('  <rect x="172" y="254" width="118" height="54" rx="6" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>')
    parts.append('  <text x="231" y="276" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">Pass 2 叶→根</text>')
    parts.append('  <text x="231" y="296" text-anchor="middle" font-size="12" fill="#0f766e">递推 Iᴬᵢ, pᴬᵢ</text>')

    parts.append('  <line x1="292" y1="281" x2="308" y2="281" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arrow-teal)"/>')
    parts.append('  <rect x="310" y="254" width="118" height="54" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>')
    parts.append('  <text x="369" y="276" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">Pass 3 根→叶</text>')
    parts.append('  <text x="369" y="296" text-anchor="middle" font-size="12" fill="#92400e">解 q̈ᵢ, aᵢ</text>')

    parts.append('  <text x="231" y="340" text-anchor="middle" font-size="12" fill="#475569">绕过稠密求逆，高自由度仿真标配</text>')
    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">同 τ 下二者 q̈ 严格等价，复杂度分叉</text>')

    # ================= 右面板: 计算量复杂度 O(n^3) vs O(n) 缩放曲线 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 复杂度标度：CRBA+分解 vs ABA</text>')

    rx0, ry0, rw, rh = 524.0, 326.0, 344.0, 234.0
    n_min, n_max = 2.0, 36.0
    c_max = 8000.0

    def nx(n: float) -> float:
        return rx0 + ((n - n_min) / (n_max - n_min)) * rw

    def cy(ops: float) -> float:
        return ry0 - (ops / c_max) * rh

    for nt in [6, 12, 18, 24, 30, 36]:
        gx = nx(float(nt))
        parts.append(f'  <line x1="{gx:.1f}" y1="92" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 20:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{nt}</text>')
    for ot in [0, 2000, 4000, 6000, 8000]:
        gy = cy(float(ot))
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        lbl = f"{ot // 1000}k" if ot > 0 else "0"
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{lbl}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="76" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 16:.1f}" y="{ry0 + 4:.1f}" font-size="12" fill="#334155">n</text>')
    parts.append(f'  <text x="{rx0 + 6:.1f}" y="72" text-anchor="start" font-size="12" fill="#334155">运算量</text>')

    ns = np.linspace(2.0, 36.0, 70)
    ops_aba = 120.0 * ns
    ops_crba = 6.0 * (ns ** 2) + 0.14 * (ns ** 3)

    pts_aba = " ".join(f"{nx(float(n)):.1f},{cy(float(v)):.1f}" for n, v in zip(ns, ops_aba))
    pts_crba = " ".join(f"{nx(float(n)):.1f},{cy(float(v)):.1f}" for n, v in zip(ns, ops_crba) if v <= c_max)
    parts.append(f'  <polyline points="{pts_aba}" fill="none" stroke="#0d9488" stroke-width="2.6"/>')
    parts.append(f'  <polyline points="{pts_crba}" fill="none" stroke="#6d28d9" stroke-width="2.6"/>')

    n_cross = 14.5
    v_cross = 120.0 * n_cross
    parts.append(f'  <line x1="{nx(n_cross):.1f}" y1="{ry0:.1f}" x2="{nx(n_cross):.1f}" y2="{cy(v_cross):.1f}" stroke="#d97706" stroke-width="1.5" stroke-dasharray="4,3"/>')
    parts.append(f'  <circle cx="{nx(n_cross):.1f}" cy="{cy(v_cross):.1f}" r="4.8" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{nx(n_cross) + 8:.1f}" y="{cy(v_cross) + 22:.1f}" font-size="12" font-weight="700" fill="#92400e">交叉点 n≈15</text>')

    parts.append(f'  <text x="{nx(25):.1f}" y="{cy(7200):.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#4c1d95">CRBA+分解 O(n³)</text>')
    parts.append(f'  <text x="{nx(35):.1f}" y="{cy(120*35) - 12:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#0f766e">ABA O(n)</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">6 轴臂 CRBA 略快；四足/人形 ABA 显著胜出</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">CRBA 显式构造对称正定 M(q)；ABA 通过 Schur 补三扫掠实现线性正动力学</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 7. gn_vs_lm_optimization_paths.svg
# ---------------------------------------------------------------------------
def build_gn_vs_lm_svg() -> str:
    parts = _svg_header_920()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 弯曲峡谷最小二乘上 GD / GN / LM 收敛轨迹对比</text>')

    x0_px, y0_px, w_px, h_px = 70.0, 336.0, 344.0, 246.0
    x1_min, x1_max = 0.0, 1.55
    x2_min, x2_max = -0.1, 1.65

    def gx(v: float) -> float:
        return x0_px + ((v - x1_min) / (x1_max - x1_min)) * w_px

    def gy(v: float) -> float:
        return y0_px - ((v - x2_min) / (x2_max - x2_min)) * h_px

    for xt in [0.0, 0.5, 1.0, 1.5]:
        px = gx(xt)
        parts.append(f'  <line x1="{px:.1f}" y1="90" x2="{px:.1f}" y2="{y0_px:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{px:.1f}" y="{y0_px + 20:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.1f}</text>')
    for yt in [0.0, 0.5, 1.0, 1.5]:
        py = gy(yt)
        parts.append(f'  <line x1="{x0_px:.1f}" y1="{py:.1f}" x2="{x0_px + w_px:.1f}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{x0_px - 8:.1f}" y="{py + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px + w_px + 12:.1f}" y2="{y0_px:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px:.1f}" y2="76" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{x0_px + w_px + 16:.1f}" y="{y0_px + 4:.1f}" font-size="12" font-style="italic" fill="#334155">x₁</text>')
    parts.append(f'  <text x="{x0_px - 6:.1f}" y="68" text-anchor="middle" font-size="12" font-style="italic" fill="#334155">x₂</text>')

    # 绘制精准参数化香蕉谷等值线: r1^2 + r2^2 = c => x1 = 1 + sqrt(c)*cos(t), x2 = 0.8*x1^2 + sqrt(c)/3.2 * sin(t)
    t_arr = np.linspace(0, 2 * math.pi, 100)
    for c_val, opac in [(0.75, 0.05), (0.36, 0.09), (0.14, 0.14), (0.04, 0.20)]:
        rc = math.sqrt(c_val)
        pts = []
        for t in t_arr:
            xv = 1.0 + rc * math.cos(t)
            yv = 0.8 * (xv ** 2) + (rc / 3.2) * math.sin(t)
            xv_c = max(x1_min + 0.02, min(x1_max - 0.02, xv))
            yv_c = max(x2_min + 0.02, min(x2_max - 0.02, yv))
            pts.append(f"{gx(xv_c):.1f},{gy(yv_c):.1f}")
        parts.append(f'  <polygon points="{" ".join(pts)}" fill="#94a3b8" fill-opacity="{opac:.2f}" stroke="#cbd5e1" stroke-width="1.1"/>')

    def res_and_jac(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x1, x2 = float(x[0]), float(x[1])
        r = np.array([x1 - 1.0, 3.2 * (x2 - 0.8 * x1 * x1)])
        J = np.array([[1.0, 0.0], [-5.12 * x1, 3.2]])
        return r, J

    # 起点 (- 实际置于 (0.20, 1.15) 或 (0.15, 0.90)) -> 从 (0.15, 1.05) 开始对比
    x_init = np.array([0.15, 1.15])
    # 1) 固定步长最速下降 GD (产生峡谷来回震荡)
    gd_pts = [x_init.copy()]
    xk = x_init.copy()
    for _ in range(12):
        r, J = res_and_jac(xk)
        g = J.T @ r
        xk = xk - 0.08 * g
        gd_pts.append(xk.copy())

    # 2) 纯 Gauss-Newton (无阻尼，先顺切线飞冲出去再靠下轮曲率拉回)
    gn_pts = [x_init.copy()]
    xk = x_init.copy()
    for _ in range(3):
        r, J = res_and_jac(xk)
        dx = -np.linalg.solve(J.T @ J, J.T @ r)
        xk = xk + dx
        gn_pts.append(xk.copy())

    # 3) Levenberg-Marquardt (信赖域阻尼控制步长平滑沿谷底直达)
    lm_pts = [x_init.copy()]
    xk = x_init.copy()
    lam = 1.8
    for _ in range(5):
        r, J = res_and_jac(xk)
        H = J.T @ J + lam * np.eye(2)
        dx = -np.linalg.solve(H, J.T @ r)
        xk = xk + dx
        lm_pts.append(xk.copy())
        lam *= 0.32

    def path_str(pts_list: list[np.ndarray]) -> str:
        return " ".join(f"{gx(float(p[0])):.1f},{gy(float(p[1])):.1f}" for p in pts_list)

    parts.append(f'  <polyline points="{path_str(gd_pts)}" fill="none" stroke="#d97706" stroke-width="2.1" stroke-dasharray="4,3"/>')
    parts.append(f'  <polyline points="{path_str(gn_pts)}" fill="none" stroke="#6d28d9" stroke-width="2.3" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{path_str(lm_pts)}" fill="none" stroke="#2563eb" stroke-width="2.8"/>')

    for p in gn_pts[1:-1]:
        parts.append(f'  <circle cx="{gx(float(p[0])):.1f}" cy="{gy(float(p[1])):.1f}" r="3.8" fill="#6d28d9" stroke="#ffffff" stroke-width="1.2"/>')
    for p in lm_pts[1:-1]:
        parts.append(f'  <circle cx="{gx(float(p[0])):.1f}" cy="{gy(float(p[1])):.1f}" r="4.0" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>')

    parts.append(f'  <circle cx="{gx(float(x_init[0])):.1f}" cy="{gy(float(x_init[1])):.1f}" r="5.0" fill="#475569" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <circle cx="{gx(1.0):.1f}" cy="{gy(0.8):.1f}" r="5.6" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>')

    parts.append(f'  <text x="{gx(0.16):.1f}" y="{gy(1.27):.1f}" font-size="12" font-weight="700" fill="#475569">初值 x⁽⁰⁾</text>')
    parts.append(f'  <text x="{gx(1.02):.1f}" y="{gy(0.8) + 22:.1f}" font-size="12" font-weight="700" fill="#0f766e">极小值 x*</text>')
    parts.append(f'  <text x="{gx(0.95):.1f}" y="{gy(0.15):.1f}" font-size="12" font-weight="700" fill="#6d28d9">纯 GN (切线冲偏)</text>')
    parts.append(f'  <text x="{gx(0.48):.1f}" y="{gy(1.44):.1f}" font-size="12" font-weight="700" fill="#b45309">GD (谷壁震荡)</text>')
    parts.append(f'  <text x="{gx(0.68):.1f}" y="{gy(0.50):.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#1d4ed8">LM 阻尼收敛</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">纯 GN 在大残差初段易过冲；LM 自动调节阻尼兼顾曲率与步长安全</text>')

    # ================= 右面板: LM 阻尼插值轨迹 Δx(λ) = -(J^TJ + λI)^-1 g =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. LM 阻尼插值轨线 Δx(λ) = -(JᵀJ+λI)⁻¹g</text>')

    ox, oy, sc = 596.0, 260.0, 88.0
    parts.append(f'  <line x1="490" y1="{oy:.1f}" x2="872" y2="{oy:.1f}" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="352" x2="{ox:.1f}" y2="78" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="876" y="{oy + 4:.1f}" font-size="12" font-style="italic" fill="#64748b">Δx₁</text>')
    parts.append(f'  <text x="{ox + 8:.1f}" y="84" font-size="12" font-style="italic" fill="#64748b">Δx₂</text>')

    # 病态 Hessian H0, 梯度 g
    ang = math.radians(32.0)
    Rmat = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
    H0 = Rmat @ np.diag([4.5, 0.45]) @ Rmat.T
    g_vec = np.array([-0.9, -1.25])

    dx_gn = -np.linalg.solve(H0, g_vec)
    evals, evecs = np.linalg.eigh(H0)
    tt = np.linspace(0, 2 * math.pi, 80)
    for lvl in [0.55, 1.15]:
        e_pts = []
        for t in tt:
            local = np.array([math.sqrt(lvl / evals[0]) * math.cos(t), math.sqrt(lvl / evals[1]) * math.sin(t)])
            world = dx_gn + evecs @ local
            px, py = ox + sc * float(world[0]), oy - sc * float(world[1])
            px_c = max(468.0, min(846.0, px))
            py_c = max(76.0, min(348.0, py))
            e_pts.append(f"{px_c:.1f},{py_c:.1f}")
        parts.append(f'  <polygon points="{" ".join(e_pts)}" fill="none" stroke="#e2e8f0" stroke-width="1.2"/>')

    # 计算连续阻尼轨迹 λ in [0, 30]
    lams = np.concatenate([[0.0], np.geomspace(0.05, 30.0, 60)])
    dxs = [(-np.linalg.solve(H0 + l * np.eye(2), g_vec)) for l in lams]
    locus_pts = " ".join(f"{ox + sc*float(p[0]):.1f},{oy - sc*float(p[1]):.1f}" for p in dxs)
    parts.append(f'  <polyline points="{locus_pts}" fill="none" stroke="#0d9488" stroke-width="3.0"/>')

    # 信赖域圆示意 (半径 R_trust = 0.96 -> 84.5px, 完全落在 x:[491,661], y:[171,341])
    rad_px = 0.96 * sc
    parts.append(f'  <circle cx="{ox:.1f}" cy="{oy:.1f}" r="{rad_px:.1f}" fill="#2563eb" fill-opacity="0.06" stroke="#2563eb" stroke-width="1.6" stroke-dasharray="5,4"/>')

    gn_px = (ox + sc * float(dx_gn[0]), oy - sc * float(dx_gn[1]))
    dx_mid = -np.linalg.solve(H0 + 1.2 * np.eye(2), g_vec)
    mid_px = (ox + sc * float(dx_mid[0]), oy - sc * float(dx_mid[1]))
    sd_dir = (-g_vec / np.linalg.norm(g_vec)) * 0.96
    sd_px = (ox + sc * float(sd_dir[0]), oy - sc * float(sd_dir[1]))

    parts.append(f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{gn_px[0]:.1f}" y2="{gn_px[1]:.1f}" stroke="#6d28d9" stroke-width="2.4" marker-end="url(#arrow-purple)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{mid_px[0]:.1f}" y2="{mid_px[1]:.1f}" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{sd_px[0]:.1f}" y2="{sd_px[1]:.1f}" stroke="#d97706" stroke-width="2.2" stroke-dasharray="4,3" marker-end="url(#arrow-amber)"/>')

    parts.append(f'  <text x="{gn_px[0] + 6:.1f}" y="{gn_px[1] + 4:.1f}" font-size="12" font-weight="700" fill="#6d28d9">λ=0: 纯 GN 步</text>')
    parts.append(f'  <text x="{mid_px[0] + 10:.1f}" y="{mid_px[1] + 10:.1f}" font-size="12" font-weight="700" fill="#0f766e">适中 λ: 折中步</text>')
    parts.append(f'  <text x="{sd_px[0] + 8:.1f}" y="{sd_px[1] - 4:.1f}" font-size="12" font-weight="700" fill="#b45309">λ→∞: 负梯度 -g</text>')
    parts.append(f'  <text x="{ox + rad_px + 8:.1f}" y="{oy + 38:.1f}" font-size="12" font-weight="700" fill="#1d4ed8">信赖域 ||Δx|| ≤ δ</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">随 λ 从 0 增至 ∞，步长单调收缩且方向光滑旋转到负梯度</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">LM 在 Gauss-Newton 曲率步与负梯度最速下降步之间实现单调信赖域插值</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 8. ekf_midpoint_and_observability.svg
# ---------------------------------------------------------------------------
def build_ekf_and_observability_svg() -> str:
    parts = _svg_header_920()
    parts.append('  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 2D 中点积分对比与先验方差 P⁻ 对增益权重的影响</text>')

    # 上半部分: 前向欧拉弦偏 vs 中点积分弧贴合
    parts.append('  <rect x="18" y="52" width="424" height="150" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="30" y="74" font-size="12" font-weight="700" fill="#1e293b">旋转推进: 前向欧拉沿切线偏出，中点法沿均值弦角落弧</text>')

    rc_x, rc_y, r_rad = 158.0, 276.0, 140.0
    th_start, th_end = math.radians(-105), math.radians(-48)
    arc_ts = np.linspace(th_start, th_end, 40)
    arc_pts = " ".join(f"{rc_x + r_rad*math.cos(t):.1f},{rc_y + r_rad*math.sin(t):.1f}" for t in arc_ts)
    parts.append(f'  <polyline points="{arc_pts}" fill="none" stroke="#1e293b" stroke-width="2.6"/>')

    sx0, sy0 = rc_x + r_rad * math.cos(th_start), rc_y + r_rad * math.sin(th_start)
    sx1, sy1 = rc_x + r_rad * math.cos(th_end), rc_y + r_rad * math.sin(th_end)
    chord = math.hypot(sx1 - sx0, sy1 - sy0)
    tx_dir, ty_dir = -math.sin(th_start), math.cos(th_start)
    ex1, ey1 = sx0 + chord * tx_dir, sy0 + chord * ty_dir

    parts.append(f'  <line x1="{sx0:.1f}" y1="{sy0:.1f}" x2="{ex1:.1f}" y2="{ey1:.1f}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5,3" marker-end="url(#arrow-red)"/>')
    parts.append(f'  <line x1="{sx0:.1f}" y1="{sy0:.1f}" x2="{sx1:.1f}" y2="{sy1:.1f}" stroke="#0d9488" stroke-width="2.4" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <circle cx="{sx0:.1f}" cy="{sy0:.1f}" r="4.5" fill="#1e293b"/>')
    parts.append(f'  <circle cx="{sx1:.1f}" cy="{sy1:.1f}" r="4.5" fill="#0d9488"/>')
    parts.append(f'  <circle cx="{ex1:.1f}" cy="{ey1:.1f}" r="4.5" fill="#dc2626"/>')

    parts.append(f'  <text x="{sx0 - 10:.1f}" y="{sy0 + 20:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">p(t_k-1)</text>')
    parts.append(f'  <text x="{ex1 + 8:.1f}" y="{ey1 + 4:.1f}" font-size="12" font-weight="700" fill="#dc2626">前向欧拉 (偏出圆弧)</text>')
    parts.append(f'  <text x="{sx1 + 8:.1f}" y="{sy1 + 10:.1f}" font-size="12" font-weight="700" fill="#0f766e">中点法 ψ_mid=ψ+δ/2</text>')

    # 下半部分: 同一 GNSS z=10.0 vs p^-=10.9, R=0.09 在不同 P^- 下的拉回位置数轴
    parts.append('  <rect x="18" y="212" width="424" height="150" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="30" y="234" font-size="12" font-weight="700" fill="#2563eb">先验方差 P⁻ 决定增益 K: z=10.0 (R=0.09) 更新 p⁻=10.9</text>')

    def px_pos(val: float) -> float:
        return 54.0 + ((val - 9.85) / (11.15 - 9.85)) * 356.0

    ax_y = 298.0
    parts.append(f'  <line x1="48" y1="{ax_y:.1f}" x2="420" y2="{ax_y:.1f}" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow-dark)"/>')
    for val, lbl, col, dy in [
        (10.00, "z=10.0", "#d97706", 24),
        (10.09, "10.09", "#dc2626", -14),
        (10.623, "10.62", "#0d9488", -14),
        (10.90, "p⁻=10.9", "#2563eb", 24),
    ]:
        px = px_pos(val)
        parts.append(f'  <line x1="{px:.1f}" y1="{ax_y - 6:.1f}" x2="{px:.1f}" y2="{ax_y + 6:.1f}" stroke="{col}" stroke-width="2.0"/>')
        parts.append(f'  <circle cx="{px:.1f}" cy="{ax_y:.1f}" r="4.5" fill="{col}"/>')
        parts.append(f'  <text x="{px:.1f}" y="{ax_y + dy:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{col}">{lbl}</text>')

    parts.append('  <text x="136" y="258" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">P⁻=0.81 (K=0.90 信测量)</text>')
    parts.append('  <text x="342" y="258" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">P⁻=0.04 (K=0.31 信先验)</text>')
    parts.append('  <text x="230" y="348" text-anchor="middle" font-size="12" fill="#475569">若误差漂大而 P⁻ 未膨胀（过自信），滤波器将拒绝正确 GNSS 纠偏</text>')
    parts.append('  <text x="232" y="388" text-anchor="middle" font-size="12" fill="#334155">EKF 离散化与协方差尺度共同决定跟踪精度与抗漂移能力</text>')

    # ================= 右面板: [p_y, ψ, b_d] 可观测性物理几何 =================
    parts.append('  <text x="688" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. [p_y, ψ, b_d] 可观测性物理直观 (det O = -v²Δt³)</text>')

    rx0, ry0, rw, rh = 524.0, 328.0, 324.0, 232.0
    t_min, t_max = 0.0, 4.0
    py_min, py_max = -0.95, 0.35

    def tx(t: float) -> float:
        return rx0 + (t / t_max) * rw

    def pyy(y: float) -> float:
        return ry0 - ((y - py_min) / (py_max - py_min)) * rh

    for tt in [0, 1, 2, 3, 4]:
        gx = tx(float(tt))
        parts.append(f'  <line x1="{gx:.1f}" y1="90" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{tt}</text>')
    for yt in [-0.8, -0.4, 0.0, 0.2]:
        gy = pyy(yt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    y_zero = pyy(0.0)
    parts.append(f'  <line x1="{rx0:.1f}" y1="{y_zero:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{y_zero:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="76" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 14:.1f}" y="{y_zero + 4:.1f}" font-size="12" fill="#334155">t (s)</text>')
    parts.append(f'  <text x="{rx0 - 4:.1f}" y="70" text-anchor="middle" font-size="12" fill="#334155">δp_y (m)</text>')

    ts = np.linspace(0.0, 4.0, 80)
    parts.append(f'  <line x1="{tx(0):.1f}" y1="{pyy(0.0):.1f}" x2="{tx(4.0):.1f}" y2="{pyy(0.0):.1f}" stroke="#dc2626" stroke-width="2.6" stroke-dasharray="6,4"/>')
    py_psi = 1.0 * 0.06 * ts
    pts_psi = " ".join(f"{tx(float(t)):.1f},{pyy(float(y)):.1f}" for t, y in zip(ts, py_psi))
    parts.append(f'  <polyline points="{pts_psi}" fill="none" stroke="#d97706" stroke-width="2.4"/>')
    py_bd = -0.5 * 1.0 * 0.10 * (ts ** 2)
    pts_bd = " ".join(f"{tx(float(t)):.1f},{pyy(float(y)):.1f}" for t, y in zip(ts, py_bd))
    parts.append(f'  <polyline points="{pts_bd}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')

    parts.append(f'  <text x="{tx(2.55):.1f}" y="{pyy(0.0) - 14:.1f}" font-size="12" font-weight="700" fill="#dc2626">v=0: 不可观 (rank=1)</text>')
    parts.append(f'  <text x="{tx(2.05):.1f}" y="{pyy(0.24) - 8:.1f}" font-size="12" font-weight="700" fill="#b45309">初始偏差 ψ₀ → 斜直线 vψ₀t</text>')
    parts.append(f'  <text x="{tx(2.35):.1f}" y="{pyy(-0.62):.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#0f766e">常偏 b_d → 抛物线 -½v b_d t²</text>')

    parts.append('  <text x="688" y="388" text-anchor="middle" font-size="12" fill="#334155">即使严格直行 (只要 v≠0)，直线与抛物线特征已可解耦出 ψ 与 b_d</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" fill="#334155">总结：中点积分削弱运动曲率误差；速度 v≠0 是耦合估计航向 ψ 与陀螺零偏 b_d 的可观测前提</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 9. consistency_joseph_and_wrap.svg
# ---------------------------------------------------------------------------
def build_consistency_joseph_svg() -> str:
    parts = _svg_header_920()
    parts.append('  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 滤波器一致性椭圆: 正常一致 vs 过度自信 (NEES)</text>')

    # 左子区域: 统计一致 (真值散布落入 95% 椭圆内)
    c1x, c1y = 128.0, 152.0
    parts.append('  <text x="128" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="#0d9488">一致估计 (NEES ≈ n)</text>')
    parts.append(f'  <ellipse cx="{c1x:.1f}" cy="{c1y:.1f}" rx="74" ry="44" transform="rotate(-18 {c1x:.1f} {c1y:.1f})" fill="#0d9488" fill-opacity="0.12" stroke="#0d9488" stroke-width="2.0"/>')
    parts.append(f'  <circle cx="{c1x:.1f}" cy="{c1y:.1f}" r="4.5" fill="#0d9488"/>')
    ok_pts = [(104, 148), (146, 134), (118, 170), (160, 158), (132, 142), (86, 164), (148, 174)]
    for px, py in ok_pts:
        parts.append(f'  <circle cx="{px}" cy="{py}" r="3.4" fill="#1e293b"/>')
    parts.append('  <text x="128" y="226" text-anchor="middle" font-size="12" fill="#334155">误差真实涨落匹配 95% 置信椭圆</text>')

    # 右旁: 严重过度自信 (估计协方差缩水，真值早已飘在 3σ 外面)
    c2x, c2y = 338.0, 152.0
    parts.append('  <text x="338" y="70" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">过度自信坍缩 (NEES=400)</text>')
    parts.append(f'  <ellipse cx="{c2x:.1f}" cy="{c2y:.1f}" rx="18" ry="11" fill="#dc2626" fill-opacity="0.18" stroke="#dc2626" stroke-width="2.0"/>')
    parts.append(f'  <circle cx="{c2x:.1f}" cy="{c2y:.1f}" r="4.0" fill="#dc2626"/>')
    parts.append(f'  <text x="{c2x:.1f}" y="{c2y - 18:.1f}" text-anchor="middle" font-size="12" fill="#dc2626">虚小 √P=0.1m</text>')
    bad_x, bad_y = 312.0, 208.0
    parts.append(f'  <line x1="{c2x:.1f}" y1="{c2y:.1f}" x2="{bad_x:.1f}" y2="{bad_y:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="4,3"/>')
    parts.append(f'  <circle cx="{bad_x:.1f}" cy="{bad_y:.1f}" r="5.0" fill="#1e293b" stroke="#ffffff" stroke-width="1.4"/>')
    parts.append(f'  <text x="{bad_x:.1f}" y="{bad_y + 20:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">真实位姿 (差 2.0m)</text>')

    # 底部小警示条: NIS 超限 vs 圆周角折叠
    parts.append('  <rect x="18" y="250" width="424" height="106" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="28" y="272" font-size="12" font-weight="700" fill="#2563eb">在线诊断与角度边界双保护:</text>')
    parts.append('  <text x="28" y="295" font-size="12" fill="#334155">1) NIS = (-0.9)²/(0.04+0.09) = 6.23 &gt; 3.84 (95% 门限) → 触发矛盾</text>')
    parts.append('  <text x="28" y="318" font-size="12" fill="#334155">2) 航向跨 ±180°: wrap(-179°-179°) = +2.0° (禁止按 -358° 修正)</text>')
    parts.append('  <text x="28" y="341" font-size="12" fill="#0f766e">3) 遇野值/丢帧仅跳过更新，绝不停掉预测以免 P 冻死失锁</text>')

    parts.append('  <text x="232" y="388" text-anchor="middle" font-size="12" fill="#334155">协方差越小不代表越准，只有满足 χ² 置信检验才是真一致</text>')

    # ================= 右面板: P_simp(K) vs P_Joseph(K) 定量曲线 =================
    parts.append('  <text x="688" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 简化更新 vs Joseph 协方差稳定性 (P⁻=0.25, R=0.09)</text>')

    rx0, ry0, rw, rh = 532.0, 326.0, 324.0, 236.0
    k_min, k_max = 0.0, 1.35
    p_min, p_max = -0.10, 0.30

    def kx(k: float) -> float:
        return rx0 + (k / k_max) * rw

    def py(p: float) -> float:
        return ry0 - ((p - p_min) / (p_max - p_min)) * rh

    for kt in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]:
        gx = kx(kt)
        parts.append(f'  <line x1="{gx:.1f}" y1="90" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{kt:.1f}</text>')
    for pt in [-0.05, 0.00, 0.05, 0.10, 0.15, 0.20, 0.25]:
        gy = py(pt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{pt:.2f}</text>')

    # 负方差危险区阴影 (P < 0)
    y_zero = py(0.0)
    parts.append(f'  <rect x="{rx0:.1f}" y="{y_zero:.1f}" width="{rw:.1f}" height="{ry0 - y_zero:.1f}" fill="#dc2626" fill-opacity="0.08"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{y_zero:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{y_zero:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="76" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 16:.1f}" y="{y_zero + 4:.1f}" font-size="12" font-style="italic" fill="#334155">K</text>')
    parts.append(f'  <text x="{rx0 - 4:.1f}" y="70" text-anchor="middle" font-size="12" fill="#334155">P_upd</text>')

    P_minus, R_val = 0.25, 0.09
    ks = np.linspace(0.0, 1.32, 100)
    p_simp = (1.0 - ks) * P_minus
    p_jos = ((1.0 - ks) ** 2) * P_minus + (ks ** 2) * R_val

    pts_simp = " ".join(f"{kx(float(k)):.1f},{py(float(v)):.1f}" for k, v in zip(ks, p_simp) if p_min <= v <= p_max)
    pts_jos = " ".join(f"{kx(float(k)):.1f},{py(float(v)):.1f}" for k, v in zip(ks, p_jos) if p_min <= v <= p_max)
    parts.append(f'  <polyline points="{pts_simp}" fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,4"/>')
    parts.append(f'  <polyline points="{pts_jos}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')

    # K = 0.40 对比 (0.15 vs 0.1044) 与最优 K* = 0.25/0.34 = 0.7353 (P* = 0.0662)
    k_sub = 0.40
    k_opt = 0.25 / 0.34
    p_opt = (0.25 * 0.09) / 0.34
    parts.append(f'  <line x1="{kx(k_sub):.1f}" y1="{py(0.1044):.1f}" x2="{kx(k_sub):.1f}" y2="{py(0.15):.1f}" stroke="#d97706" stroke-width="1.8"/>')
    parts.append(f'  <circle cx="{kx(k_sub):.1f}" cy="{py(0.15):.1f}" r="4.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.4"/>')
    parts.append(f'  <circle cx="{kx(k_sub):.1f}" cy="{py(0.1044):.1f}" r="4.5" fill="#0d9488" stroke="#ffffff" stroke-width="1.4"/>')
    parts.append(f'  <circle cx="{kx(k_opt):.1f}" cy="{py(p_opt):.1f}" r="5.2" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')

    parts.append(f'  <text x="{kx(k_sub) + 8:.1f}" y="{py(0.155) - 6:.1f}" font-size="12" font-weight="700" fill="#dc2626">简化式 K=0.4 → 0.150 (偏高)</text>')
    parts.append(f'  <line x1="{kx(k_sub) - 4:.1f}" y1="{py(0.1044) + 3:.1f}" x2="600" y2="220" stroke="#0d9488" stroke-width="1.2"/>')
    parts.append('  <text x="546" y="233" font-size="12" font-weight="700" fill="#0f766e">Joseph → 0.1044</text>')
    parts.append(f'  <text x="{kx(k_opt) + 10:.1f}" y="{py(p_opt) + 22:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#2563eb">唯一极小点 K*=0.735 (0.0662)</text>')
    parts.append(f'  <text x="{kx(1.14):.1f}" y="{py(-0.045):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">简化式越界跌成负方差</text>')

    parts.append('  <text x="688" y="388" text-anchor="middle" font-size="12" fill="#334155">Joseph 式是严格凸正定抛物线，任意限幅或舍入均不破正定</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" fill="#334155">总结：线上依靠 NIS/NEES 核验统计一致性与角度包裹，数值实现依靠 Joseph 更新守住 P 半正定性</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 10. factor_graph_springs_and_mahony.svg
# ---------------------------------------------------------------------------
def build_factor_graph_and_mahony_svg() -> str:
    parts = _svg_header_920()
    parts.append('  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 三节点因子图“弹簧链”均摊平差 (x₀=0 锚定)</text>')

    # 左面板: 3 个水平轨道清晰比对: 纯里程计 vs 地图约束因子图 vs 闭环回环均摊
    tracks = [
        ("纯里程计无闭环", [(0.0, "x₀=0"), (1.0, "x₁=1.00"), (2.0, "x₂=2.00")], "#64748b", 104.0, "两段步长各 +1.00，未消化外部纠偏", 24),
        ("地图因子 z_map=2.4", [(0.0, "x₀=0"), (1.133, "x₁=1.133"), (2.267, "x₂=2.267")], "#2563eb", 194.0, "历史 x₁ 同步修至 1.133 (各段均分 +0.133)", 24),
        ("回环因子 z_loop=1.7", [(0.0, "x₀=0"), (0.90, "x₁=0.90"), (1.80, "x₂=1.80")], "#0d9488", 284.0, "闭环收缩均摊每边，末端与 1.7m 平衡", 54),
    ]

    def fx(val: float) -> float:
        return 56.0 + (val / 2.65) * 356.0

    # 竖向基准线 x=0, 1.0, 2.0
    for xv in [0.0, 1.0, 2.0]:
        parts.append(f'  <line x1="{fx(xv):.1f}" y1="68" x2="{fx(xv):.1f}" y2="342" stroke="#e2e8f0" stroke-width="1.2" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{fx(xv):.1f}" y="362" text-anchor="middle" font-size="12" fill="#64748b">{xv:.1f} m</text>')

    for title, pts, col, y_row, desc, dy_desc in tracks:
        parts.append(f'  <text x="32" y="{y_row - 30:.1f}" font-size="12" font-weight="700" fill="{col}">{title}</text>')
        parts.append(f'  <line x1="{fx(pts[0][0]):.1f}" y1="{y_row:.1f}" x2="{fx(pts[1][0]):.1f}" y2="{y_row:.1f}" stroke="{col}" stroke-width="3.4"/>')
        parts.append(f'  <line x1="{fx(pts[1][0]):.1f}" y1="{y_row:.1f}" x2="{fx(pts[2][0]):.1f}" y2="{y_row:.1f}" stroke="{col}" stroke-width="3.4"/>')
        for x_val, lbl in pts:
            parts.append(f'  <circle cx="{fx(x_val):.1f}" cy="{y_row:.1f}" r="5.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
            parts.append(f'  <text x="{fx(x_val):.1f}" y="{y_row - 10:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">{lbl}</text>')
        parts.append(f'  <text x="48" y="{y_row + dy_desc:.1f}" font-size="12" fill="#475569">{desc}</text>')

    # 绘制回环边或地图拉绳虚线提示
    parts.append(f'  <circle cx="{fx(2.4):.1f}" cy="194" r="4.8" fill="#d97706" stroke="#ffffff" stroke-width="1.3"/>')
    parts.append(f'  <line x1="{fx(2.267):.1f}" y1="194" x2="{fx(2.4):.1f}" y2="194" stroke="#d97706" stroke-width="2.0" stroke-dasharray="3,2"/>')
    parts.append(f'  <text x="{fx(2.4) + 8:.1f}" y="198" font-size="12" font-weight="700" fill="#d97706">z=2.4</text>')

    parts.append(f'  <path d="M {fx(0):.1f} 288 Q {fx(0.85):.1f} 316 {fx(1.7):.1f} 288" fill="none" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{fx(0.85):.1f}" y="317" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">回环边 1.7m</text>')

    parts.append('  <text x="232" y="388" text-anchor="middle" font-size="12" fill="#334155">因子图优化同时更新全部历史节点，将冲突均摊至全轨迹</text>')

    # ================= 右面板: Mahony 互补滤波频域互补 + 叉乘姿态纠偏 =================
    parts.append('  <text x="688" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. Mahony 频域互补 (上) 与重力叉乘 e=âₘ×v_g (下)</text>')

    # 上子图: 高通 Gyro vs 低通 Accel 幅频归一互补曲线 (log 频率轴 f_n in [0.05, 20] wrt cutoff=1)
    rx0, ry0, rw, rh = 530.0, 202.0, 330.0, 114.0
    u_min, u_max = -1.3, 1.3  # log10(w/wc)

    def wx(u: float) -> float:
        return rx0 + ((u - u_min) / (u_max - u_min)) * rw

    def my(mag: float) -> float:
        return ry0 - (mag / 1.15) * rh

    for ut, lbl in [(-1.0, "0.1ω_c"), (0.0, "ω_c"), (1.0, "10ω_c")]:
        gx = wx(ut)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ry0 - rh:.1f}" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 16:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{lbl}</text>')
    for mt in [0.0, 0.5, 1.0]:
        gy = my(mt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{mt:.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0 - rh - 10:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 16:.1f}" y="{ry0 + 4:.1f}" font-size="12" fill="#334155">ω</text>')

    us = np.linspace(-1.25, 1.25, 90)
    rat = 10.0 ** us
    lp = 1.0 / (1.0 + rat)
    hp = rat / (1.0 + rat)
    pts_lp = " ".join(f"{wx(float(u)):.1f},{my(float(v)):.1f}" for u, v in zip(us, lp))
    pts_hp = " ".join(f"{wx(float(u)):.1f},{my(float(v)):.1f}" for u, v in zip(us, hp))
    parts.append(f'  <polyline points="{pts_lp}" fill="none" stroke="#d97706" stroke-width="2.4"/>')
    parts.append(f'  <polyline points="{pts_hp}" fill="none" stroke="#2563eb" stroke-width="2.4"/>')
    parts.append(f'  <line x1="{wx(-1.25):.1f}" y1="{my(1.0):.1f}" x2="{wx(1.25):.1f}" y2="{my(1.0):.1f}" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="5,3"/>')

    parts.append('  <text x="542" y="168" font-size="12" font-weight="700" fill="#d97706">低通 Accel (定水平)</text>')
    parts.append('  <text x="854" y="168" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">高通 Gyro (追动态)</text>')
    parts.append(f'  <text x="{wx(0.0):.1f}" y="{my(1.0) - 10:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">全频段平坦总响应 = 1</text>')

    # 下子图: 机体系矢量叉乘纠偏示意图 (v_g 估计垂直 vs a_m 实测比力倾斜)
    parts.append('  <rect x="476" y="232" width="424" height="134" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    ox, oy = 598.0, 342.0
    parts.append(f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{ox:.1f}" y2="252" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{ox - 46:.1f}" y2="266" stroke="#d97706" stroke-width="2.6" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <path d="M {ox - 24:.1f} {298:.1f} A 38 38 0 0 1 {ox:.1f} {292:.1f}" fill="none" stroke="#dc2626" stroke-width="2.2" marker-end="url(#arrow-red)"/>')
    parts.append(f'  <text x="{ox + 8:.1f}" y="256" font-size="12" font-weight="700" fill="#2563eb">估计 v_g = Rᵀe_z</text>')
    parts.append(f'  <text x="{ox - 50:.1f}" y="256" text-anchor="end" font-size="12" font-weight="700" fill="#d97706">实测比力 âₘ</text>')
    parts.append(f'  <text x="{ox - 34:.1f}" y="310" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">误差 e</text>')

    parts.append('  <text x="716" y="256" font-size="12" font-weight="700" fill="#0f172a">SO(3) 叉乘反馈闭环:</text>')
    parts.append('  <text x="716" y="279" font-size="12" fill="#dc2626">e = âₘ × v_g (正比 sinθ)</text>')
    parts.append('  <text x="716" y="302" font-size="12" fill="#334155">b_g ← b_g - Kᵢ e Δt</text>')
    parts.append('  <text x="716" y="325" font-size="12" fill="#0f766e">ω_corr = ωₘ - b_g + Kₚ e</text>')
    parts.append('  <text x="716" y="348" font-size="12" fill="#64748b">实机输出扣零偏 1.2°</text>')

    parts.append('  <text x="688" y="388" text-anchor="middle" font-size="12" fill="#334155">低算力电控首选：兼顾零偏消除与抗重力长期不漂</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" fill="#334155">总结：因子图全局平差把冲突均摊至全轨迹节点；Mahony 经互补频响与叉乘抑制零偏漂移</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        FIG_DIR / "crba_vs_aba_tree_dynamics.svg": build_crba_vs_aba_svg(),
        FIG_DIR / "gn_vs_lm_optimization_paths.svg": build_gn_vs_lm_svg(),
        FIG_DIR / "ekf_midpoint_and_observability.svg": build_ekf_and_observability_svg(),
        FIG_DIR / "consistency_joseph_and_wrap.svg": build_consistency_joseph_svg(),
        FIG_DIR / "factor_graph_springs_and_mahony.svg": build_factor_graph_and_mahony_svg(),
    }
    for path, svg_text in outputs.items():
        path.write_text(svg_text + "\n", encoding="utf-8")
        ET.parse(path)
        print(f"[生成并校验通过] {path.relative_to(ROOT_DIR)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
