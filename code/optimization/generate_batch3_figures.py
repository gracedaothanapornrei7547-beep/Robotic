"""生成一、数学基础与三、数值优化与求解器的精准矢量线条图（SVG）。

生成目录: docs/assets/figures/
1. nullspace_orthogonal_projection.svg  — 行空间正交投影 P、零空间投影 N 与梯度正交性
2. zoh_vs_euler_discretization.svg      — 阶梯输入下 ZOH 精确采样与 Forward Euler 对比（轨迹与稳定域）
3. sqp_and_solver_paths.svg             — 两轮 GN-SQP 非线性缺陷收敛与 ADMM/IPM/Active-Set 对比路径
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
    ]
    out = ["  <defs>"]
    for mid, color in markers:
        out.append(
            f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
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
    ]


def build_nullspace_projection_svg() -> str:
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：R^2 中的正交分解 v = Pv + Nv =================
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 行空间 R(Jᵀ) 与零空间 ker(J) 正交分解</text>')
    ox, oy, scale = 178.0, 224.0, 44.0

    def p2px(x: float, y: float) -> tuple[float, float]:
        return ox + scale * x, oy - scale * y

    # 坐标轴
    parts.append(f'  <line x1="60" y1="{oy:.1f}" x2="404" y2="{oy:.1f}" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="336" x2="{ox:.1f}" y2="62" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="410" y="{oy + 5:.1f}" font-size="12" font-style="italic" fill="#64748b">x₁</text>')
    parts.append(f'  <text x="{ox + 8:.1f}" y="68" font-size="12" font-style="italic" fill="#64748b">x₂</text>')

    # 零空间直线 x1 = x2 (斜率 +1) 与行空间直线 x1 + x2 = 0 (斜率 -1)
    n_lo, n_hi = p2px(-1.7, -1.7), p2px(2.3, 2.3)
    r_lo, r_hi = p2px(-1.7, 1.7), p2px(2.15, -2.15)
    parts.append(f'  <line x1="{n_lo[0]:.1f}" y1="{n_lo[1]:.1f}" x2="{n_hi[0]:.1f}" y2="{n_hi[1]:.1f}" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="6,4"/>')
    parts.append(f'  <line x1="{r_lo[0]:.1f}" y1="{r_lo[1]:.1f}" x2="{r_hi[0]:.1f}" y2="{r_hi[1]:.1f}" stroke="#6d28d9" stroke-width="2.0" stroke-dasharray="6,4"/>')
    parts.append(f'  <text x="{n_hi[0] + 6:.1f}" y="{n_hi[1] + 4:.1f}" font-size="12" font-weight="700" fill="#0f766e">ker(J₁): x₁=x₂</text>')
    parts.append(f'  <text x="{r_hi[0] + 8:.1f}" y="{r_hi[1] - 4:.1f}" font-size="12" font-weight="700" fill="#4c1d95">R(J₁ᵀ): x₁=-x₂</text>')

    # 算例向量 v = [3, -1], Pv = [2, -2], Nv = [1, 1]
    V_p = p2px(3.0, -1.0)
    PV_p = p2px(2.0, -2.0)
    NV_p = p2px(1.0, 1.0)

    # 矩形虚线投影引导线与直角标记
    parts.append(f'  <line x1="{PV_p[0]:.1f}" y1="{PV_p[1]:.1f}" x2="{V_p[0]:.1f}" y2="{V_p[1]:.1f}" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{NV_p[0]:.1f}" y1="{NV_p[1]:.1f}" x2="{V_p[0]:.1f}" y2="{V_p[1]:.1f}" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,3"/>')
    ra = p2px(0.25, 0.25)
    rb = p2px(0.50, 0.00)
    rc = p2px(0.25, -0.25)
    parts.append(f'  <polyline points="{ra[0]:.1f},{ra[1]:.1f} {rb[0]:.1f},{rb[1]:.1f} {rc[0]:.1f},{rc[1]:.1f}" fill="none" stroke="#475569" stroke-width="1.4"/>')

    # 矢量箭头
    parts.append(f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{PV_p[0]:.1f}" y2="{PV_p[1]:.1f}" stroke="#6d28d9" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{NV_p[0]:.1f}" y2="{NV_p[1]:.1f}" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="{oy:.1f}" x2="{V_p[0]:.1f}" y2="{V_p[1]:.1f}" stroke="#d97706" stroke-width="2.8" marker-end="url(#arrow-amber)"/>')

    parts.append(f'  <text x="{V_p[0] + 8:.1f}" y="{V_p[1] - 8:.1f}" font-size="12" font-weight="700" fill="#92400e">v = [3, -1]ᵀ</text>')
    parts.append(f'  <text x="{PV_p[0] - 10:.1f}" y="{PV_p[1] + 22:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#4c1d95">Pv = [2, -2]ᵀ</text>')
    parts.append(f'  <text x="{NV_p[0] - 10:.1f}" y="{NV_p[1] - 10:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#0f766e">Nv = [1, 1]ᵀ</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">J₁=[1, -1]: (Pv)ᵀ(Nv)=0, P=J₁†J₁, N=I-P</text>')

    # ================= 右面板：零空间与 KKT 一阶最优性对偶几何 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 约束流形切空间与 KKT 驻点正交性</text>')
    cx, cy = 682.0, 234.0

    parts.append('  <ellipse cx="730" cy="148" rx="112" ry="68" transform="rotate(-18 730 148)" fill="none" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append('  <ellipse cx="730" cy="148" rx="74" ry="44" transform="rotate(-18 730 148)" fill="none" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append('  <circle cx="730" cy="148" r="3.8" fill="#64748b"/>')
    parts.append('  <text x="739" y="144" font-size="12" fill="#475569">无约束极小点</text>')

    # 可行流形曲线 c(z) = 0 与切线 ker(Jc)
    parts.append('  <path d="M 508 298 Q 664 198 848 276" fill="none" stroke="#1e293b" stroke-width="2.6"/>')
    parts.append('  <text x="842" y="298" text-anchor="end" font-size="12" font-weight="700" fill="#1e293b">可行曲线 c(z)=0</text>')

    parts.append('  <line x1="564" y1="242" x2="800" y2="226" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="6,4"/>')
    parts.append('  <line x1="682" y1="234" x2="766" y2="228" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="770" y="216" font-size="12" font-weight="700" fill="#0f766e">切方向 d (J_c d=0)</text>')

    # 目标负梯度与约束法向梯度平衡: nabla J + J_c^T lambda = 0
    parts.append('  <line x1="682" y1="234" x2="672" y2="112" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append('  <text x="662" y="114" text-anchor="end" font-size="12" font-weight="700" fill="#1e40af">-∇J (目标下降)</text>')
    parts.append('  <line x1="682" y1="234" x2="691" y2="338" stroke="#d97706" stroke-width="2.6" marker-end="url(#arrow-amber)"/>')
    parts.append('  <text x="702" y="330" font-size="12" font-weight="700" fill="#92400e">∇J = -J_cᵀλ</text>')

    parts.append('  <polyline points="681,220 695,219 696,233" fill="none" stroke="#475569" stroke-width="1.3"/>')
    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="#f59e0b" stroke="#0f172a" stroke-width="1.8"/>')
    parts.append('  <text x="668" y="256" text-anchor="end" font-size="12" font-weight="700" fill="#0f172a">最优点 x*</text>')

    parts.append('  <text x="690" y="366" text-anchor="middle" font-size="12" fill="#334155">最优点沿 ker(J_c) 方向导数为零 (∇Jᵀd = 0)</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">即 ∇J 完全落在约束行空间 span(J_cᵀ) 内</text>')

    # 底部总结横条
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">正交分解 v = Pv + Nv 隔离任务优先级，与约束优化 KKT 一阶驻点条件同源</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_zoh_vs_euler_svg() -> str:
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：双积分器阶跃响应 p(t) (ZOH 精确积分 vs Euler) =================
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 双积分器位置轨迹：精确 ZOH vs 前向欧拉</text>')
    x0_px, y0_px, w_px, h_px = 76.0, 326.0, 336.0, 236.0
    t_max, p_max = 0.32, 0.44

    def tx(t: float) -> float:
        return x0_px + (t / t_max) * w_px

    def py(p: float) -> float:
        return y0_px - (p / p_max) * h_px

    for k in range(1, 4):
        tk = k * 0.1
        gx = tx(tk)
        parts.append(f'  <line x1="{gx:.1f}" y1="90" x2="{gx:.1f}" y2="{y0_px:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{y0_px + 20:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{tk:.1f}</text>')
    for p_tick in [0.1, 0.2, 0.3, 0.4]:
        gy = py(p_tick)
        parts.append(f'  <line x1="{x0_px:.1f}" y1="{gy:.1f}" x2="{x0_px + w_px:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{x0_px - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{p_tick:.1f}</text>')

    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px + w_px + 12:.1f}" y2="{y0_px:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px:.1f}" y2="78" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{x0_px + w_px - 6:.1f}" y="{y0_px + 34:.1f}" text-anchor="end" font-size="12" fill="#334155">时间 t (s)</text>')
    parts.append(f'  <text x="{x0_px + 6:.1f}" y="72" text-anchor="start" font-size="12" fill="#334155">位置 p (m)</text>')

    pts_cont = " ".join(
        f"{tx(0.01 * i):.1f},{py(0.01 * i + (0.01 * i) ** 2):.1f}"
        for i in range(31)
    )
    parts.append(f'  <polyline points="{pts_cont}" fill="none" stroke="#2563eb" stroke-width="2.6"/>')

    dt = 0.1
    zoh_pts = [(k * dt, (k * dt) + (k * dt) ** 2) for k in range(4)]
    eul_pts = [(0.0, 0.0)]
    pk, vk = 0.0, 1.0
    for k in range(1, 4):
        pk = pk + dt * vk
        vk = vk + dt * 2.0
        eul_pts.append((k * dt, pk))

    eul_line = " ".join(f"{tx(t):.1f},{py(p):.1f}" for t, p in eul_pts)
    parts.append(f'  <polyline points="{eul_line}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,4"/>')

    for k, ((tz, pz), (te, pe)) in enumerate(zip(zoh_pts, eul_pts)):
        parts.append(f'  <circle cx="{tx(tz):.1f}" cy="{py(pz):.1f}" r="4.8" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
        if k > 0:
            parts.append(f'  <circle cx="{tx(te):.1f}" cy="{py(pe):.1f}" r="4.5" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>')

    parts.append(f'  <text x="{tx(0.1) - 8:.1f}" y="{py(0.11) - 10:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#1e40af">0.11</text>')
    parts.append(f'  <text x="{tx(0.1) + 8:.1f}" y="{py(0.10) + 16:.1f}" font-size="12" font-weight="700" fill="#92400e">0.10</text>')
    parts.append(f'  <text x="{tx(0.3) - 8:.1f}" y="{py(0.39) - 12:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#1e40af">ZOH 0.39</text>')
    parts.append(f'  <text x="{tx(0.3) - 4:.1f}" y="{py(0.36) + 22:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">Euler 0.36</text>')

    parts.append('  <line x1="92" y1="104" x2="122" y2="104" stroke="#2563eb" stroke-width="2.6"/>')
    parts.append('  <text x="128" y="108" font-size="12" fill="#1e293b">连续解与精确 ZOH 采样</text>')
    parts.append('  <line x1="92" y1="128" x2="122" y2="128" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,4"/>')
    parts.append('  <text x="128" y="132" font-size="12" fill="#1e293b">前向欧拉近似 (缺二阶项)</text>')
    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">常值输入 u=2 下 ZOH 节点精确落于连续曲线</text>')

    # ================= 右面板：离散复平面单位圆与阻尼振子特征值映射 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 复平面稳定域对比 (阻尼振子, dt=0.25 s)</text>')
    cx, cy, r_unit = 650.0, 214.0, 48.0

    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r_unit:.1f}" fill="#0d9488" fill-opacity="0.12" stroke="#0d9488" stroke-width="2.2"/>')
    parts.append(f'  <line x1="518" y1="{cy:.1f}" x2="848" y2="{cy:.1f}" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="344" x2="{cx:.1f}" y2="74" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="854" y="{cy + 4:.1f}" font-size="12" font-style="italic" fill="#475569">Re(z)</text>')
    parts.append(f'  <text x="{cx + 8:.1f}" y="82" font-size="12" font-style="italic" fill="#475569">Im(z)</text>')
    parts.append(f'  <text x="{cx + r_unit + 6:.1f}" y="{cy + 16:.1f}" font-size="12" fill="#0f766e">1</text>')
    parts.append(f'  <text x="{cx - r_unit - 18:.1f}" y="{cy + 16:.1f}" font-size="12" fill="#0f766e">-1</text>')

    lam_c = -1.0 + 1j * math.sqrt(99.0)
    z_zoh = np.exp(lam_c * 0.25)
    z_eul = 1.0 + 0.25 * lam_c

    def z2px(z: complex) -> tuple[float, float]:
        return cx + r_unit * float(z.real), cy - r_unit * float(z.imag)

    for z_val in (z_zoh, z_zoh.conjugate()):
        zx, zy = z2px(z_val)
        parts.append(f'  <circle cx="{zx:.1f}" cy="{zy:.1f}" r="5.0" fill="#6d28d9" stroke="#ffffff" stroke-width="1.5"/>')
    zx_pos, zy_pos = z2px(z_zoh)
    parts.append(f'  <text x="{zx_pos - 12:.1f}" y="{zy_pos - 12:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#4c1d95">ZOH |z|={abs(z_zoh):.2f}&lt;1</text>')

    for z_val in (z_eul, z_eul.conjugate()):
        ex, ey = z2px(z_val)
        parts.append(f'  <circle cx="{ex:.1f}" cy="{ey:.1f}" r="5.0" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>')
    ex_pos, ey_pos = z2px(z_eul)
    parts.append(f'  <text x="{ex_pos + 12:.1f}" y="{ey_pos + 4:.1f}" font-size="12" font-weight="700" fill="#92400e">Euler |z|={abs(z_eul):.2f}&gt;1</text>')
    parts.append(f'  <text x="{ex_pos + 12:.1f}" y="{ey_pos + 22:.1f}" font-size="12" fill="#92400e">(数值发散)</text>')

    parts.append('  <text x="546" y="130" font-size="12" font-weight="600" fill="#0f766e">单位圆 |z|&lt;1</text>')
    parts.append('  <text x="546" y="149" font-size="12" fill="#0f766e">稳定域</text>')

    parts.append('  <text x="690" y="366" text-anchor="middle" font-size="12" fill="#334155">ZOH 严格保稳：Re(λ)&lt;0 ⟺ |exp(λ·dt)|&lt;1</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">前向欧拉仅在 |1+λ·dt|&lt;1 圆盘内稳定</text>')

    # 底部总结横条
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Van Loan 增广矩阵指数一步求取精确 (Ad, Bd)，避免欧拉截断与大步长失稳</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_sqp_solver_paths_svg() -> str:
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：两轮 GN-SQP 在约束流形 x1 = u^2 上的轨迹 =================
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 两轮 GN-SQP 在非线性流形上的线性化修复</text>')
    x0_px, y0_px, w_px, h_px = 78.0, 336.0, 326.0, 246.0
    u_min, u_max = 0.90, 1.32
    x_min, x_max = 0.85, 1.65

    def u2px(u_val: float) -> float:
        return x0_px + ((u_val - u_min) / (u_max - u_min)) * w_px

    def x2px(x_val: float) -> float:
        return y0_px - ((x_val - x_min) / (x_max - x_min)) * h_px

    for ut in [1.0, 1.1, 1.2, 1.3]:
        gx = u2px(ut)
        parts.append(f'  <line x1="{gx:.1f}" y1="90" x2="{gx:.1f}" y2="{y0_px:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{y0_px + 20:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{ut:.1f}</text>')
    for xt in [1.0, 1.2, 1.4, 1.6]:
        gy = x2px(xt)
        parts.append(f'  <line x1="{x0_px:.1f}" y1="{gy:.1f}" x2="{x0_px + w_px:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{x0_px - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{xt:.1f}</text>')

    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px + w_px + 12:.1f}" y2="{y0_px:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px:.1f}" y2="78" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{x0_px + w_px + 16:.1f}" y="{y0_px + 4:.1f}" font-size="12" font-style="italic" fill="#334155">u</text>')
    parts.append(f'  <text x="{x0_px - 6:.1f}" y="72" text-anchor="middle" font-size="12" font-style="italic" fill="#334155">x₁</text>')

    # 真实非线性约束曲线 x1 = u^2
    curve_pts = " ".join(
        f"{u2px(0.92 + 0.01 * i):.1f},{x2px((0.92 + 0.01 * i) ** 2):.1f}"
        for i in range(39)
    )
    parts.append(f'  <polyline points="{curve_pts}" fill="none" stroke="#1e293b" stroke-width="2.6"/>')
    parts.append(f'  <text x="{u2px(1.25):.1f}" y="{x2px(1.56) - 10:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#1e293b">可行曲线 x₁=u²</text>')

    # 第 0 轮切线 (在 u=1 处: x1 = 1 + 2*(u-1))
    parts.append(f'  <line x1="{u2px(0.94):.1f}" y1="{x2px(0.88):.1f}" x2="{u2px(1.24):.1f}" y2="{x2px(1.48):.1f}" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{u2px(1.24) + 6:.1f}" y="{x2px(1.48) - 6:.1f}" font-size="12" font-weight="600" fill="#2563eb">第1轮切线</text>')

    # SQP 迭代轨迹: P0(1,1) -> P1(1.2, 1.4) -> P2(1.2213, 1.4911) -> P*(1.2247, 1.5)
    p0 = (1.0, 1.0)
    p1 = (1.2, 1.4)
    p2 = (1.221302, 1.491124)
    pstar = (math.sqrt(1.5), 1.5)

    parts.append(f'  <line x1="{u2px(p0[0]):.1f}" y1="{x2px(p0[1]):.1f}" x2="{u2px(p1[0]):.1f}" y2="{x2px(p1[1]):.1f}" stroke="#2563eb" stroke-width="2.2" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <line x1="{u2px(p1[0]):.1f}" y1="{x2px(p1[1]):.1f}" x2="{u2px(p2[0]):.1f}" y2="{x2px(p2[1]):.1f}" stroke="#0d9488" stroke-width="2.2" marker-end="url(#arrow-teal)"/>')

    parts.append(f'  <line x1="{u2px(1.2):.1f}" y1="{x2px(1.40):.1f}" x2="{u2px(1.2):.1f}" y2="{x2px(1.44):.1f}" stroke="#dc2626" stroke-width="2.4"/>')
    parts.append(f'  <text x="{u2px(1.2) + 8:.1f}" y="{x2px(1.42) + 12:.1f}" font-size="12" font-weight="700" fill="#dc2626">缺陷 0.04</text>')

    parts.append(f'  <circle cx="{u2px(p0[0]):.1f}" cy="{x2px(p0[1]):.1f}" r="4.8" fill="#64748b" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <circle cx="{u2px(p1[0]):.1f}" cy="{x2px(p1[1]):.1f}" r="4.8" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <circle cx="{u2px(pstar[0]):.1f}" cy="{x2px(pstar[1]):.1f}" r="5.2" fill="#dc2626" stroke="#ffffff" stroke-width="1.5"/>')

    parts.append(f'  <text x="{u2px(p0[0]) + 10:.1f}" y="{x2px(p0[1]) + 4:.1f}" font-size="12" font-weight="700" fill="#475569">初值 z⁽⁰⁾ (1, 1)</text>')
    parts.append(f'  <text x="{u2px(p1[0]) - 10:.1f}" y="{x2px(p1[1]) - 4:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">z⁽¹⁾ (1.2, 1.4)</text>')
    parts.append(f'  <text x="{u2px(pstar[0]) - 12:.1f}" y="{x2px(pstar[1]) - 10:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">z* (1.225, 1.5)</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">单轮 QP 产生缺陷 0.04；二轮后降至 0.00045</text>')

    # ================= 右面板：同一标量 QP (min 0.5(x-3)^2, x<=2) 三种求解轨迹 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 标量 QP 三大求解器收敛轨迹 (最优 x*=2)</text>')
    rx0, ry0, rw, rh = 524.0, 336.0, 326.0, 246.0
    k_max, xv_min, xv_max = 5.3, 0.9, 3.15

    def kx(k_val: float) -> float:
        return rx0 + (k_val / k_max) * rw

    def xy(x_val: float) -> float:
        return ry0 - ((x_val - xv_min) / (xv_max - xv_min)) * rh

    for kt in range(6):
        gx = kx(float(kt))
        parts.append(f'  <line x1="{gx:.1f}" y1="90" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 20:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{kt}</text>')
    for xt in [1.0, 1.5, 2.0, 2.5, 3.0]:
        gy = xy(xt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{xt:.1f}</text>')

    y_bound = xy(2.0)
    parts.append(f'  <rect x="{rx0:.1f}" y="90" width="{rw:.1f}" height="{y_bound - 90:.1f}" fill="#dc2626" fill-opacity="0.06"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{y_bound:.1f}" x2="{rx0 + rw:.1f}" y2="{y_bound:.1f}" stroke="#1e293b" stroke-width="2.0" stroke-dasharray="6,4"/>')
    parts.append(f'  <text x="{rx0 + rw - 10:.1f}" y="114" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">不可行区域 x &gt; 2</text>')
    parts.append(f'  <text x="{rx0 + rw - 10:.1f}" y="133" text-anchor="end" font-size="12" fill="#b91c1c">(边界 x = 2)</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="78" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 14:.1f}" y="{ry0 + 4:.1f}" font-size="12" fill="#334155">迭代步</text>')
    parts.append(f'  <text x="{rx0 - 6:.1f}" y="72" text-anchor="middle" font-size="12" font-style="italic" fill="#334155">x</text>')

    # ADMM 原始变量 x^(j) (j=1..5): [1.5, 2.25, 2.375, 2.1875, 2.09375] (注意允许暂越边界 x>2)
    admm_pts = [(1, 1.5), (2, 2.25), (3, 2.375), (4, 2.1875), (5, 2.09375)]
    admm_poly = " ".join(f"{kx(k):.1f},{xy(x):.1f}" for k, x in admm_pts)
    parts.append(f'  <polyline points="{admm_poly}" fill="none" stroke="#d97706" stroke-width="2.4"/>')
    for k, x in admm_pts:
        parts.append(f'  <circle cx="{kx(k):.1f}" cy="{xy(x):.1f}" r="4.4" fill="#d97706" stroke="#ffffff" stroke-width="1.4"/>')

    # IPM 中心路径 (对应 mu = 2 -> 0.75 -> 0.11 -> 0.0101 -> 0, 始终严格内点 x < 2)
    ipm_pts = [(0, 1.0), (1, 1.5), (2, 1.9), (3, 1.99), (4, 2.0)]
    ipm_poly = " ".join(f"{kx(k):.1f},{xy(x):.1f}" for k, x in ipm_pts)
    parts.append(f'  <polyline points="{ipm_poly}" fill="none" stroke="#2563eb" stroke-width="2.4"/>')
    for k, x in ipm_pts:
        parts.append(f'  <circle cx="{kx(k):.1f}" cy="{xy(x):.1f}" r="4.4" fill="#2563eb" stroke="#ffffff" stroke-width="1.4"/>')

    # Active Set: 无约束候选 x=3 不可行 -> 激活 x=2 两步即精确收敛
    as_pts = [(0, 3.0), (1, 2.0)]
    as_poly = " ".join(f"{kx(k):.1f},{xy(x):.1f}" for k, x in as_pts)
    parts.append(f'  <polyline points="{as_poly}" fill="none" stroke="#0d9488" stroke-width="2.4" stroke-dasharray="5,3"/>')
    for k, x in as_pts:
        parts.append(f'  <circle cx="{kx(k):.1f}" cy="{xy(x):.1f}" r="4.8" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>')

    # 图例与点注解
    parts.append(f'  <text x="{kx(0) + 12:.1f}" y="{xy(2.75):.1f}" font-size="12" font-weight="700" fill="#0d9488">Active Set: 3 → 2</text>')
    parts.append(f'  <text x="{kx(3) + 6:.1f}" y="{xy(2.375) - 10:.1f}" font-size="12" font-weight="700" fill="#b45309">ADMM x (可暂越界)</text>')
    parts.append(f'  <text x="{kx(2) - 6:.1f}" y="{xy(1.9) + 22:.1f}" font-size="12" font-weight="700" fill="#1d4ed8">IPM 中心路径 (内点)</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">ADMM 截断回拉；IPM 严格内点逼近；Active Set 跳至边界</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">SQP 通过迭代线性化消减非线性缺陷；三类 QP 求解器在收敛轨迹与可行性上各具权衡</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        FIG_DIR / "nullspace_orthogonal_projection.svg": build_nullspace_projection_svg(),
        FIG_DIR / "zoh_vs_euler_discretization.svg": build_zoh_vs_euler_svg(),
        FIG_DIR / "sqp_and_solver_paths.svg": build_sqp_solver_paths_svg(),
    }
    for path, svg_text in outputs.items():
        path.write_text(svg_text + "\n", encoding="utf-8")
        ET.parse(path)
        print(f"[生成并校验通过] {path.relative_to(ROOT_DIR)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
