"""生成二、运动学与动力学其余专题的精准矢量线条图（SVG）。

生成目录: docs/assets/figures/
1. five_bar_closed_chain.svg        — 平面五杆闭链几何与斜轴三维提升示意图
2. 2r_dynamics_model.svg            — 竖直平面 2R 动力学受力与 RNEA 双向递推原理图
3. floating_base_srbd_friction.svg  — 浮动基座 SRBD 力矩平衡与接触摩擦锥/线性棱锥对比
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent.parent
FIG_DIR = ROOT_DIR / "docs" / "assets" / "figures"

if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from test_five_bar import L1, L2, five_bar_fk_2d  # noqa: E402

FONT_FAMILY = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"
MONO_FAMILY = "'JetBrains Mono', 'Fira Code', 'Consolas', monospace"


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


def _svg_header(width: int = 880, height: int = 410) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        f'  <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="12" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
    ]


def _arc_svg_ccw(cx: float, cy: float, r: float, deg1: float, deg2: float) -> str:
    """标准数学逆时针角度（x右 y上）在 SVG 中的圆弧路径。"""
    a1, a2 = math.radians(deg1), math.radians(deg2)
    x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
    x2, y2 = cx + r * math.cos(a2), cy - r * math.sin(a2)
    sweep = 0 if deg2 >= deg1 else 1
    large = 1 if abs(deg2 - deg1) > 180.0 else 0
    return f"M {x1:.2f} {y1:.2f} A {r:.2f} {r:.2f} 0 {large} {sweep} {x2:.2f} {y2:.2f}"


def build_five_bar_svg() -> str:
    parts = _svg_header(880, 415)
    parts.append('  <line x1="440" y1="22" x2="440" y2="392" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：真实参数五杆闭链 (l1=0.130, l2=0.160, l3=0.055) =================
    th1_deg, th2_deg = -132.0, -48.0
    th1, th2 = math.radians(th1_deg), math.radians(th2_deg)
    A, C, B, L2d = five_bar_fk_2d(th1, th2)
    m = 0.5 * (A + C)

    ox, oy, scale = 224.0, 96.0, 760.0

    def px(pt: np.ndarray) -> tuple[float, float]:
        return ox + scale * float(pt[0]), oy - scale * float(pt[1])

    O_p = (ox, oy)
    A_p = px(A)
    C_p = px(C)
    B_p = px(B)
    M_p = px(m)
    L_p = px(L2d)

    parts.append('  <text x="224" y="34" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">1. 平面五杆闭链与双圆交点 (branch=-1)</text>')
    # x-z 局部坐标轴
    parts.append(f'  <line x1="78" y1="{oy:.1f}" x2="386" y2="{oy:.1f}" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="342" x2="{ox:.1f}" y2="56" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="392" y="{oy + 5:.1f}" font-size="12.5" font-style="italic" fill="#475569">x</text>')
    parts.append(f'  <text x="{ox + 7:.1f}" y="63" font-size="12.5" font-style="italic" fill="#475569">z</text>')

    # 仅在 B 点下侧绘制交点引导圆弧（以 A、C 为圆心，半径 L2）
    r2_px = L2 * scale
    ang_AB = math.degrees(math.atan2(B[1] - A[1], B[0] - A[0]))
    ang_CB = math.degrees(math.atan2(B[1] - C[1], B[0] - C[0]))
    parts.append(f'  <path d="{_arc_svg_ccw(A_p[0], A_p[1], r2_px, ang_AB - 26, ang_AB + 26)}" fill="none" stroke="#93c5fd" stroke-width="1.6" stroke-dasharray="4,3"/>')
    parts.append(f'  <path d="{_arc_svg_ccw(C_p[0], C_p[1], r2_px, ang_CB - 26, ang_CB + 26)}" fill="none" stroke="#93c5fd" stroke-width="1.6" stroke-dasharray="4,3"/>')

    # AC 连线与垂线 m -> B (h n)
    parts.append(f'  <line x1="{A_p[0]:.2f}" y1="{A_p[1]:.2f}" x2="{C_p[0]:.2f}" y2="{C_p[1]:.2f}" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{M_p[0]:.2f}" y1="{M_p[1]:.2f}" x2="{B_p[0]:.2f}" y2="{B_p[1]:.2f}" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="4,3"/>')

    # 连杆
    parts.append(f'  <line x1="{O_p[0]:.2f}" y1="{O_p[1]:.2f}" x2="{A_p[0]:.2f}" y2="{A_p[1]:.2f}" stroke="#1e293b" stroke-width="5.0" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{O_p[0]:.2f}" y1="{O_p[1]:.2f}" x2="{C_p[0]:.2f}" y2="{C_p[1]:.2f}" stroke="#1e293b" stroke-width="5.0" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{A_p[0]:.2f}" y1="{A_p[1]:.2f}" x2="{B_p[0]:.2f}" y2="{B_p[1]:.2f}" stroke="#334155" stroke-width="4.0" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{C_p[0]:.2f}" y1="{C_p[1]:.2f}" x2="{B_p[0]:.2f}" y2="{B_p[1]:.2f}" stroke="#334155" stroke-width="4.0" stroke-linecap="round"/>')
    # 足端延长段 B -> L
    parts.append(f'  <line x1="{B_p[0]:.2f}" y1="{B_p[1]:.2f}" x2="{L_p[0]:.2f}" y2="{L_p[1]:.2f}" stroke="#2563eb" stroke-width="4.2" stroke-linecap="round"/>')

    # 角度弧线 θ1, θ2
    parts.append(f'  <path d="{_arc_svg_ccw(O_p[0], O_p[1], 32, 0, -48)}" fill="none" stroke="#0d9488" stroke-width="1.6"/>')
    parts.append(f'  <text x="{O_p[0] + 42:.1f}" y="{O_p[1] + 15:.1f}" font-size="12" font-weight="600" fill="#0d9488">θ₂</text>')
    parts.append(f'  <path d="{_arc_svg_ccw(O_p[0], O_p[1], 24, -180, -132)}" fill="none" stroke="#2563eb" stroke-width="1.6"/>')
    parts.append(f'  <text x="{O_p[0] - 54:.1f}" y="{O_p[1] + 15:.1f}" font-size="12" font-weight="600" fill="#2563eb">θ₁</text>')

    # 关键点
    for pt, r, fill in [
        (O_p, 5.2, "#ffffff"),
        (A_p, 4.6, "#ffffff"),
        (C_p, 4.6, "#ffffff"),
        (M_p, 3.5, "#0d9488"),
        (B_p, 4.8, "#ffffff"),
        (L_p, 5.4, "#2563eb"),
    ]:
        parts.append(f'  <circle cx="{pt[0]:.2f}" cy="{pt[1]:.2f}" r="{r}" fill="{fill}" stroke="#0f172a" stroke-width="1.9"/>')

    parts.append(f'  <text x="{O_p[0] - 16:.1f}" y="{O_p[1] - 8:.1f}" font-size="12.5" font-weight="700" fill="#0f172a">O</text>')
    parts.append(f'  <text x="{A_p[0] - 18:.1f}" y="{A_p[1] + 4:.1f}" font-size="12.5" font-weight="700" fill="#0f172a">A</text>')
    parts.append(f'  <text x="{C_p[0] + 11:.1f}" y="{C_p[1] + 4:.1f}" font-size="12.5" font-weight="700" fill="#0f172a">C</text>')
    parts.append(f'  <text x="{M_p[0] + 8:.1f}" y="{M_p[1] - 6:.1f}" font-size="12" font-weight="600" fill="#0d9488">m</text>')
    parts.append(f'  <text x="{M_p[0] + 7:.1f}" y="{(M_p[1] + B_p[1]) / 2:.1f}" font-size="12" font-weight="600" fill="#0d9488">h·n</text>')
    parts.append(f'  <text x="{B_p[0] - 18:.1f}" y="{B_p[1] + 8:.1f}" font-size="12.5" font-weight="700" fill="#0f172a">B</text>')
    parts.append(f'  <text x="{L_p[0] + 11:.1f}" y="{L_p[1] + 5:.1f}" font-size="12.5" font-weight="700" fill="#2563eb">L₂D (足端)</text>')

    parts.append(f'  <text x="{(O_p[0] + A_p[0]) / 2 - 22:.1f}" y="{(O_p[1] + A_p[1]) / 2 + 12:.1f}" font-size="12" fill="#1e293b">l₁</text>')
    parts.append(f'  <text x="{(O_p[0] + C_p[0]) / 2 + 14:.1f}" y="{(O_p[1] + C_p[1]) / 2 + 12:.1f}" font-size="12" fill="#1e293b">l₁</text>')
    parts.append(f'  <text x="{(A_p[0] + B_p[0]) / 2 - 20:.1f}" y="{(A_p[1] + B_p[1]) / 2 + 10:.1f}" font-size="12" fill="#334155">l₂</text>')
    parts.append(f'  <text x="{(C_p[0] + B_p[0]) / 2 + 11:.1f}" y="{(C_p[1] + B_p[1]) / 2 + 10:.1f}" font-size="12" fill="#334155">l₂</text>')
    parts.append(f'  <text x="{(B_p[0] + L_p[0]) / 2 + 12:.1f}" y="{(B_p[1] + L_p[1]) / 2 + 4:.1f}" font-size="12" font-weight="600" fill="#2563eb">l₃</text>')

    parts.append('  <text x="224" y="384" text-anchor="middle" font-size="12.5" fill="#334155">l₁=0.130, l₂=0.160, l₃=0.055 m, k=1.34375</text>')

    # ================= 右面板：斜轴 u 绕转提升至三维 =================
    ox2, oy2 = 640.0, 128.0
    parts.append('  <text x="658" y="34" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">2. 斜轴三维提升 pᴸ = Rᵤ(θ₃)p₂D</text>')

    # 3D 坐标轴 (+x 右, +z 上, +y 左下透视)
    parts.append(f'  <line x1="510" y1="{oy2:.1f}" x2="825" y2="{oy2:.1f}" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox2:.1f}" y1="344" x2="{ox2:.1f}" y2="56" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox2:.1f}" y1="{oy2:.1f}" x2="{ox2 - 86:.1f}" y2="{oy2 + 52:.1f}" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="831" y="{oy2 + 5:.1f}" font-size="12.5" font-style="italic" fill="#475569">x</text>')
    parts.append(f'  <text x="{ox2 + 7:.1f}" y="63" font-size="12.5" font-style="italic" fill="#475569">z</text>')
    parts.append(f'  <text x="{ox2 - 98:.1f}" y="{oy2 + 64:.1f}" font-size="12.5" font-style="italic" fill="#475569">y</text>')

    # 斜轴 u = [sin60°, 0, cos60°] 向下延伸至腿部区域与向上指向轴向
    ux, uz = math.sin(math.radians(60.0)), math.cos(math.radians(60.0))
    # 画轴线（穿过原点）
    u_top = (ox2 + 74 * ux, oy2 - 74 * uz)
    u_bot = (ox2 - 190 * ux, oy2 + 190 * uz)
    parts.append(f'  <line x1="{u_bot[0]:.1f}" y1="{u_bot[1]:.1f}" x2="{u_top[0]:.1f}" y2="{u_top[1]:.1f}" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <text x="{u_top[0] + 10:.1f}" y="{u_top[1] + 4:.1f}" font-size="12.5" font-weight="700" fill="#d97706">斜轴 u (γ=60°)</text>')
    # γ = 60° 夹角弧
    parts.append(f'  <path d="{_arc_svg_ccw(ox2, oy2, 34, 30, 90)}" fill="none" stroke="#d97706" stroke-width="1.5"/>')
    parts.append(f'  <text x="{ox2 + 18:.1f}" y="{oy2 - 38:.1f}" font-size="12" font-weight="600" fill="#d97706">γ</text>')

    # 平面足端 p_2D (位于 x-z 平面下方，略偏前)
    p2d_px = (ox2 + 34.0, oy2 + 185.0)
    # 旋转后三维足端 p^L (向 +y 侧偏出)
    p3d_px = (ox2 - 64.0, oy2 + 216.0)
    # 圆弧轨线示意 θ3 转动
    parts.append(f'  <line x1="{ox2:.1f}" y1="{oy2:.1f}" x2="{p2d_px[0]:.1f}" y2="{p2d_px[1]:.1f}" stroke="#64748b" stroke-width="2.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{ox2:.1f}" y1="{oy2:.1f}" x2="{p3d_px[0]:.1f}" y2="{p3d_px[1]:.1f}" stroke="#1e293b" stroke-width="3.2"/>')
    parts.append(f'  <path d="M {p2d_px[0]:.1f} {p2d_px[1]:.1f} Q {ox2 - 12:.1f} {oy2 + 236:.1f} {p3d_px[0]:.1f} {p3d_px[1]:.1f}" fill="none" stroke="#2563eb" stroke-width="2.0" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <text x="{ox2 - 6:.1f}" y="{oy2 + 236:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#2563eb">绕 u 旋转 θ₃</text>')

    # ∂p^L / ∂θ3 = u × p^L 切向矢量
    parts.append(f'  <line x1="{p3d_px[0]:.1f}" y1="{p3d_px[1]:.1f}" x2="{p3d_px[0] - 58:.1f}" y2="{p3d_px[1] - 18:.1f}" stroke="#dc2626" stroke-width="2.2" marker-end="url(#arrow-red)"/>')
    parts.append(f'  <text x="{p3d_px[0] - 62:.1f}" y="{p3d_px[1] - 24:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">u × pᴸ</text>')

    parts.append(f'  <circle cx="{ox2:.1f}" cy="{oy2:.1f}" r="5.0" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>')
    parts.append(f'  <circle cx="{p2d_px[0]:.1f}" cy="{p2d_px[1]:.1f}" r="4.8" fill="#ffffff" stroke="#64748b" stroke-width="2"/>')
    parts.append(f'  <circle cx="{p3d_px[0]:.1f}" cy="{p3d_px[1]:.1f}" r="5.4" fill="#2563eb" stroke="#0f172a" stroke-width="2"/>')

    parts.append(f'  <text x="{p2d_px[0] + 10:.1f}" y="{p2d_px[1] + 5:.1f}" font-size="12.5" font-weight="600" fill="#475569">p₂D (x-z 平面)</text>')
    parts.append(f'  <text x="{p3d_px[0] - 10:.1f}" y="{p3d_px[1] + 22:.1f}" text-anchor="end" font-size="12.5" font-weight="700" fill="#0f172a">pᴸ (三维足端)</text>')

    parts.append('  <text x="658" y="384" text-anchor="middle" font-size="12.5" fill="#334155">θ₃ 旋转同时改变 x, y, z 分量，其雅可比列为 ∂pᴸ/∂θ₃ = u × pᴸ</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_2r_dynamics_svg() -> str:
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：竖直平面 2R 动力学模型 =================
    ox, oy, scale = 114.0, 304.0, 290.0
    l1, l2 = 0.5, 0.4
    q1, q2 = math.radians(24.0), math.radians(52.0)
    p1 = np.array([l1 * math.cos(q1), l1 * math.sin(q1)])
    pe = p1 + np.array([l2 * math.cos(q1 + q2), l2 * math.sin(q1 + q2)])
    pc1 = 0.5 * p1
    pc2 = p1 + 0.5 * (pe - p1)

    def px(pt: np.ndarray) -> tuple[float, float]:
        return ox + scale * float(pt[0]), oy - scale * float(pt[1])

    O_p = (ox, oy)
    P1_p, Pe_p, C1_p, C2_p = px(p1), px(pe), px(pc1), px(pc2)

    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 竖直平面 2R 动力学物理模型</text>')
    parts.append(f'  <line x1="78" y1="{oy:.1f}" x2="412" y2="{oy:.1f}" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="346" x2="{ox:.1f}" y2="66" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="418" y="{oy + 5:.1f}" font-size="12" font-style="italic" fill="#475569">x</text>')
    parts.append(f'  <text x="{ox - 16:.1f}" y="72" font-size="12" font-style="italic" fill="#475569">y</text>')

    parts.append('  <line x1="384" y1="74" x2="384" y2="122" stroke="#d97706" stroke-width="2.2" marker-end="url(#arrow-amber)"/>')
    parts.append('  <text x="372" y="102" text-anchor="end" font-size="12" font-weight="700" fill="#92400e">g₀=[0,-g,0]ᵀ</text>')

    parts.append(f'  <line x1="{O_p[0]:.2f}" y1="{O_p[1]:.2f}" x2="{P1_p[0]:.2f}" y2="{P1_p[1]:.2f}" stroke="#1e293b" stroke-width="7.0" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{P1_p[0]:.2f}" y1="{P1_p[1]:.2f}" x2="{Pe_p[0]:.2f}" y2="{Pe_p[1]:.2f}" stroke="#334155" stroke-width="5.5" stroke-linecap="round"/>')

    parts.append(f'  <line x1="{C1_p[0]:.2f}" y1="{C1_p[1]:.2f}" x2="{C1_p[0]:.2f}" y2="{C1_p[1] + 54:.2f}" stroke="#d97706" stroke-width="2.1" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <line x1="{C2_p[0]:.2f}" y1="{C2_p[1]:.2f}" x2="{C2_p[0]:.2f}" y2="{C2_p[1] + 44:.2f}" stroke="#d97706" stroke-width="2.1" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <text x="{C1_p[0] + 6:.1f}" y="{C1_p[1] + 58:.1f}" font-size="12" font-weight="600" fill="#92400e">m₁g</text>')
    parts.append(f'  <text x="{C2_p[0]:.1f}" y="{C2_p[1] + 62:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#92400e">m₂g</text>')

    parts.append(f'  <path d="{_arc_svg_ccw(O_p[0], O_p[1], 28, 36, 130)}" fill="none" stroke="#6d28d9" stroke-width="2.0" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <text x="{O_p[0] - 28:.1f}" y="{O_p[1] - 28:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#4c1d95">τ₁</text>')
    parts.append(f'  <path d="{_arc_svg_ccw(P1_p[0], P1_p[1], 22, -45, 45)}" fill="none" stroke="#0d9488" stroke-width="2.0" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <text x="{P1_p[0] + 28:.1f}" y="{P1_p[1] + 5:.1f}" font-size="12" font-weight="700" fill="#0f766e">τ₂</text>')

    for pt, r, fill in [(O_p, 5.2, "#ffffff"), (P1_p, 4.8, "#ffffff"), (Pe_p, 4.4, "#475569")]:
        parts.append(f'  <circle cx="{pt[0]:.2f}" cy="{pt[1]:.2f}" r="{r}" fill="{fill}" stroke="#0f172a" stroke-width="2"/>')
    for c_pt in (C1_p, C2_p):
        parts.append(f'  <circle cx="{c_pt[0]:.2f}" cy="{c_pt[1]:.2f}" r="5.5" fill="#f59e0b" stroke="#0f172a" stroke-width="1.8"/>')

    parts.append(f'  <text x="{C1_p[0] - 18:.1f}" y="{C1_p[1] - 20:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">p_c1(m₁,I₁)</text>')
    parts.append(f'  <text x="{C2_p[0] - 12:.1f}" y="{C2_p[1] - 12:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#92400e">p_c2(m₂,I₂)</text>')
    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">同一模型交叉校验拉格朗日与 RNEA/ABA</text>')

    # ================= 右面板：RNEA 正向运动 / 反向负载双向递推 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. RNEA 正向运动与反向负载递推</text>')

    nodes = [
        (690, 96, "基座 0 (虚拟重力)", "v₀=0, a₀=[0,-g₀]"),
        (690, 202, "连杆 1 (关节 1)", "ω₁, α₁, a_c1 → F₁, N₁"),
        (690, 308, "连杆 2 (末端连杆)", "ω₂, α₂, a_c2 → F₂, N₂"),
    ]
    for cx, cy, t1, t2 in nodes:
        parts.append(f'  <rect x="{cx - 102}" y="{cy - 28}" width="204" height="56" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.6"/>')
        parts.append(f'  <text x="{cx}" y="{cy - 6}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{t1}</text>')
        parts.append(f'  <text x="{cx}" y="{cy + 15}" text-anchor="middle" font-size="12" fill="#475569">{t2}</text>')

    parts.append('  <line x1="564" y1="98" x2="564" y2="306" stroke="#6d28d9" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append('  <text x="550" y="160" text-anchor="end" font-size="12" font-weight="700" fill="#4c1d95">正向递推</text>')
    parts.append('  <text x="550" y="180" text-anchor="end" font-size="12" fill="#4c1d95">位置/速度</text>')
    parts.append('  <text x="550" y="200" text-anchor="end" font-size="12" fill="#4c1d95">质心加速度</text>')
    parts.append('  <text x="550" y="220" text-anchor="end" font-size="12" fill="#4c1d95">O(n) 扫掠</text>')

    parts.append('  <line x1="816" y1="306" x2="816" y2="98" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="830" y="160" text-anchor="start" font-size="12" font-weight="700" fill="#0f766e">反向递推</text>')
    parts.append('  <text x="830" y="180" text-anchor="start" font-size="12" fill="#0f766e">汇总子树力</text>')
    parts.append('  <text x="830" y="200" text-anchor="start" font-size="12" fill="#0f766e">力矩平移</text>')
    parts.append('  <text x="830" y="220" text-anchor="start" font-size="12" fill="#0f766e">τᵢ=zᵢᵀnᵢ</text>')

    parts.append('  <line x1="690" y1="124" x2="690" y2="172" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arrow-blue)"/>')
    parts.append('  <line x1="690" y1="230" x2="690" y2="278" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arrow-blue)"/>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">免组装 M 与 C，逆动力学复杂度严格 O(n)</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">正向推运动、反向传负载，基座向上虚拟加速度 a₀=[0,-g₀] 统一计入重力</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_srbd_friction_svg() -> str:
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：浮动基座 SRBD 力与力矩平衡 =================
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 浮动基座单刚体动力学 (SRBD)</text>')
    parts.append('  <line x1="42" y1="322" x2="424" y2="322" stroke="#475569" stroke-width="2.0"/>')
    for gx in range(56, 416, 18):
        parts.append(f'  <line x1="{gx}" y1="322" x2="{gx - 7}" y2="331" stroke="#94a3b8" stroke-width="1.2"/>')

    com = (230.0, 168.0)
    parts.append('  <g transform="translate(230,168) rotate(-7)">')
    parts.append('    <rect x="-112" y="-24" width="224" height="48" rx="10" fill="#f5f3ff" stroke="#6d28d9" stroke-width="2.4"/>')
    parts.append('  </g>')

    h2, k2, f2 = (138.0, 182.0), (114.0, 250.0), (130.0, 322.0)
    h1, k1, f1 = (322.0, 160.0), (302.0, 240.0), (324.0, 322.0)
    for hip, knee, foot in [(h2, k2, f2), (h1, k1, f1)]:
        parts.append(f'  <line x1="{hip[0]:.1f}" y1="{hip[1]:.1f}" x2="{knee[0]:.1f}" y2="{knee[1]:.1f}" stroke="#475569" stroke-width="4.2" stroke-linecap="round"/>')
        parts.append(f'  <line x1="{knee[0]:.1f}" y1="{knee[1]:.1f}" x2="{foot[0]:.1f}" y2="{foot[1]:.1f}" stroke="#475569" stroke-width="3.6" stroke-linecap="round"/>')
        parts.append(f'  <circle cx="{hip[0]:.1f}" cy="{hip[1]:.1f}" r="4.0" fill="#ffffff" stroke="#1e293b" stroke-width="1.8"/>')
        parts.append(f'  <circle cx="{knee[0]:.1f}" cy="{knee[1]:.1f}" r="3.6" fill="#ffffff" stroke="#1e293b" stroke-width="1.6"/>')
        parts.append(f'  <circle cx="{foot[0]:.1f}" cy="{foot[1]:.1f}" r="4.6" fill="#0f172a"/>')

    parts.append(f'  <line x1="{com[0]:.1f}" y1="{com[1]:.1f}" x2="{f2[0]:.1f}" y2="{f2[1]:.1f}" stroke="#0d9488" stroke-width="1.7" stroke-dasharray="5,4" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <line x1="{com[0]:.1f}" y1="{com[1]:.1f}" x2="{f1[0]:.1f}" y2="{f1[1]:.1f}" stroke="#0d9488" stroke-width="1.7" stroke-dasharray="5,4" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="172" y="258" font-size="12" font-weight="700" fill="#0f766e">r₂</text>')
    parts.append('  <text x="284" y="254" font-size="12" font-weight="700" fill="#0f766e">r₁</text>')

    parts.append(f'  <line x1="{f2[0]:.1f}" y1="{f2[1]:.1f}" x2="{f2[0] + 12:.1f}" y2="{f2[1] - 68:.1f}" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <line x1="{f1[0]:.1f}" y1="{f1[1]:.1f}" x2="{f1[0] + 16:.1f}" y2="{f1[1] - 92:.1f}" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <text x="{f2[0] - 42:.1f}" y="{f2[1] - 88:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">F₂(45N)</text>')
    parts.append(f'  <text x="{f1[0] + 22:.1f}" y="{f1[1] - 94:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#1e40af">F₁(55N)</text>')

    parts.append(f'  <line x1="{com[0]:.1f}" y1="{com[1]:.1f}" x2="{com[0]:.1f}" y2="{com[1] + 82:.1f}" stroke="#d97706" stroke-width="2.6" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <text x="{com[0] + 8:.1f}" y="{com[1] + 76:.1f}" font-size="12" font-weight="700" fill="#92400e">mg</text>')
    parts.append(f'  <circle cx="{com[0]:.1f}" cy="{com[1]:.1f}" r="6.5" fill="#f59e0b" stroke="#0f172a" stroke-width="2"/>')
    parts.append(f'  <text x="{com[0]:.1f}" y="{com[1] - 44:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">质心 p_G(m, I_W)</text>')

    parts.append('  <text x="230" y="364" text-anchor="middle" font-size="12" fill="#334155">ma_G=ΣFᵢ+mg，I_Wα+ω×(I_Wω)=Σrᵢ×Fᵢ</text>')
    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">前后足力差值直接产生俯仰力矩</text>')

    # ================= 右面板：足端接触摩擦锥与线性化四棱锥 =================
    cx, cz = 690.0, 320.0
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 摩擦圆锥与内接线性四棱锥</text>')

    top_y = 148.0
    rx, ry = 88.0, 30.0
    parts.append(
        f'  <path d="M {cx:.1f} {cz:.1f} L {cx - rx:.1f} {top_y:.1f} '
        f'A {rx:.1f} {ry:.1f} 0 1 0 {cx + rx:.1f} {top_y:.1f} Z" '
        f'fill="#3b82f6" fill-opacity="0.10" stroke="none"/>'
    )
    parts.append(f'  <line x1="{cx:.1f}" y1="{cz:.1f}" x2="{cx - rx:.1f}" y2="{top_y:.1f}" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,4"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="{cz:.1f}" x2="{cx + rx:.1f}" y2="{top_y:.1f}" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,4"/>')
    parts.append(f'  <ellipse cx="{cx:.1f}" cy="{top_y:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="#3b82f6" fill-opacity="0.10" stroke="#2563eb" stroke-width="2.0" stroke-dasharray="5,4"/>')

    k45 = 0.7071
    p_fl = (cx - rx * k45 - 16, top_y + ry * k45)
    p_fr = (cx + rx * k45 - 16, top_y + ry * k45)
    p_br = (cx + rx * k45 + 16, top_y - ry * k45)
    p_bl = (cx - rx * k45 + 16, top_y - ry * k45)

    pts_sq = " ".join(f"{p[0]:.1f},{p[1]:.1f}" for p in [p_fl, p_fr, p_br, p_bl])
    parts.append(f'  <polygon points="{pts_sq}" fill="#0d9488" fill-opacity="0.16" stroke="#0d9488" stroke-width="2.1"/>')
    for p in (p_fl, p_fr, p_br, p_bl):
        parts.append(f'  <line x1="{cx:.1f}" y1="{cz:.1f}" x2="{p[0]:.1f}" y2="{p[1]:.1f}" stroke="#0d9488" stroke-width="1.7"/>')

    parts.append(f'  <line x1="536" y1="{cz:.1f}" x2="848" y2="{cz:.1f}" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="{cz:.1f}" x2="{cx:.1f}" y2="76" stroke="#64748b" stroke-width="1.5" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="{cz:.1f}" x2="{cx - 56:.1f}" y2="{cz + 22:.1f}" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="854" y="{cz + 4:.1f}" font-size="12" font-style="italic" fill="#475569">Fₓ</text>')
    parts.append(f'  <text x="{cx + 10:.1f}" y="84" font-size="12" font-style="italic" fill="#475569">F_z(≥0)</text>')
    parts.append(f'  <text x="{cx - 74:.1f}" y="{cz + 26:.1f}" font-size="12" font-style="italic" fill="#475569">Fᵧ</text>')

    f_tip = (cx + 34.0, top_y + 18.0)
    parts.append(f'  <line x1="{cx:.1f}" y1="{cz:.1f}" x2="{f_tip[0]:.1f}" y2="{f_tip[1]:.1f}" stroke="#d97706" stroke-width="2.6" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <text x="{f_tip[0] - 12:.1f}" y="{f_tip[1] - 6:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#92400e">Fᵢ</text>')
    parts.append(f'  <circle cx="{cx:.1f}" cy="{cz:.1f}" r="4.8" fill="#0f172a"/>')

    parts.append('  <text x="676" y="106" text-anchor="end" font-size="12" font-weight="700" fill="#1e40af">圆锥 √(Fₓ²+Fᵧ²)≤μF_z</text>')
    parts.append('  <text x="814" y="218" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">内接四棱锥</text>')
    parts.append('  <text x="814" y="238" text-anchor="middle" font-size="12" fill="#0f766e">|Fₓ|,|Fᵧ|≤μ_in·F_z</text>')

    parts.append('  <text x="690" y="364" text-anchor="middle" font-size="12" fill="#334155">单侧支撑 F_z≥0，μ_in=μ/√2 保证角点不滑</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">线性不等式可直接送入 Convex MPC / WBC-QP</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">SRBD 以接触力与力臂驱动机身位姿，内接棱锥将二阶摩擦锥线性化为 QP 约束</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        FIG_DIR / "five_bar_closed_chain.svg": build_five_bar_svg(),
        FIG_DIR / "2r_dynamics_model.svg": build_2r_dynamics_svg(),
        FIG_DIR / "floating_base_srbd_friction.svg": build_srbd_friction_svg(),
    }
    for path, svg_text in outputs.items():
        path.write_text(svg_text + "\n", encoding="utf-8")
        ET.parse(path)
        print(f"[生成并校验通过] {path.relative_to(ROOT_DIR)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
