"""生成雅可比矩阵专题的精准矢量线条图（SVG）。

生成目录: docs/assets/figures/
1. 2r_jacobian_geometry.svg      — 平面 2R 几何定义、雅可比列方向与第 5 节数值算例矢量图
2. 2r_singularity_ellipsoid.svg  — 满秩常规构型与边界奇异构型的速度可操作度椭圆对比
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

from test_jacobian import fk_2r, jacobian_2r  # noqa: E402

FONT_FAMILY = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"
MONO_FAMILY = "'JetBrains Mono', 'Fira Code', 'Consolas', monospace"


def _to_px(p: np.ndarray, origin: tuple[float, float], scale: float) -> tuple[float, float]:
    return origin[0] + scale * float(p[0]), origin[1] - scale * float(p[1])


def _arc_path(
    cx: float, cy: float, r: float, deg_start: float, deg_end: float
) -> str:
    """标准数学逆时针角度（x向右、y向上）在 SVG 坐标系下的圆弧路径。"""
    a1 = math.radians(deg_start)
    a2 = math.radians(deg_end)
    x1, y1 = cx + r * math.cos(a1), cy - r * math.sin(a1)
    x2, y2 = cx + r * math.cos(a2), cy - r * math.sin(a2)
    sweep = 0 if deg_end >= deg_start else 1
    large = 1 if abs(deg_end - deg_start) > 180.0 else 0
    return f"M {x1:.2f} {y1:.2f} A {r:.2f} {r:.2f} 0 {large} {sweep} {x2:.2f} {y2:.2f}"


def _defs_markers() -> str:
    markers = [
        ("arrow-gray", "#64748b"),
        ("arrow-blue", "#2563eb"),
        ("arrow-teal", "#0d9488"),
        ("arrow-red", "#dc2626"),
        ("arrow-amber", "#d97706"),
        ("arrow-purple", "#6d28d9"),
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


def _svg_header(width: int = 880, height: int = 400) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        f'  <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="12" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
    ]


def _ground_hatch(ox: float, oy: float) -> list[str]:
    lines = [
        f'  <line x1="{ox - 20:.1f}" y1="{oy:.1f}" x2="{ox + 20:.1f}" y2="{oy:.1f}" '
        f'stroke="#475569" stroke-width="2"/>'
    ]
    for dx in (-16, -8, 0, 8, 16):
        lines.append(
            f'  <line x1="{ox + dx:.1f}" y1="{oy:.1f}" x2="{ox + dx - 6:.1f}" y2="{oy + 9:.1f}" '
            f'stroke="#94a3b8" stroke-width="1.3"/>'
        )
    return lines


def build_geometry_svg() -> str:
    l1, l2 = 0.3, 0.2
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：一般构型与 Jacobian 列几何 =================
    ox1, oy1, s1_px = 132.0, 316.0, 410.0
    q_left = np.deg2rad([35.0, 50.0])
    p1_l = np.array([l1 * np.cos(q_left[0]), l1 * np.sin(q_left[0])])
    pe_l = fk_2r(q_left, l1, l2)
    j_l = jacobian_2r(q_left, l1, l2)

    O_l = (ox1, oy1)
    P1_l = _to_px(p1_l, O_l, s1_px)
    Pe_l = _to_px(pe_l, O_l, s1_px)

    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 一般构型与 Jacobian 各列几何意义</text>')
    parts.append(f'  <line x1="88" y1="{oy1:.1f}" x2="408" y2="{oy1:.1f}" stroke="#64748b" stroke-width="1.4" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox1:.1f}" y1="342" x2="{ox1:.1f}" y2="66" stroke="#64748b" stroke-width="1.4" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="416" y="{oy1 + 5:.1f}" font-size="12" font-style="italic" fill="#475569">x</text>')
    parts.append(f'  <text x="{ox1 - 16:.1f}" y="72" font-size="12" font-style="italic" fill="#475569">y</text>')
    parts.extend(_ground_hatch(ox1, oy1))

    parts.append(f'  <line x1="{O_l[0]:.2f}" y1="{O_l[1]:.2f}" x2="{Pe_l[0]:.2f}" y2="{Pe_l[1]:.2f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    ext_len = 72.0
    ext_x = P1_l[0] + ext_len * math.cos(q_left[0])
    ext_y = P1_l[1] - ext_len * math.sin(q_left[0])
    parts.append(f'  <line x1="{P1_l[0]:.2f}" y1="{P1_l[1]:.2f}" x2="{ext_x:.2f}" y2="{ext_y:.2f}" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="5,4"/>')

    parts.append(f'  <line x1="{O_l[0]:.2f}" y1="{O_l[1]:.2f}" x2="{P1_l[0]:.2f}" y2="{P1_l[1]:.2f}" stroke="#1e293b" stroke-width="5.5" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{P1_l[0]:.2f}" y1="{P1_l[1]:.2f}" x2="{Pe_l[0]:.2f}" y2="{Pe_l[1]:.2f}" stroke="#334155" stroke-width="4.5" stroke-linecap="round"/>')

    parts.append(f'  <path d="{_arc_path(O_l[0], O_l[1], 44, 0, 35)}" fill="none" stroke="#6d28d9" stroke-width="1.6"/>')
    parts.append(f'  <text x="{ox1 + 52:.1f}" y="302" font-size="12" font-weight="600" fill="#4c1d95">q₁</text>')
    parts.append(f'  <path d="{_arc_path(P1_l[0], P1_l[1], 36, 35, 85)}" fill="none" stroke="#0d9488" stroke-width="1.6"/>')
    parts.append(f'  <text x="{P1_l[0] + 34:.1f}" y="{P1_l[1] - 32:.1f}" font-size="12" font-weight="600" fill="#0f766e">q₂</text>')

    s_j = 210.0
    j1_tip = (Pe_l[0] + s_j * float(j_l[0, 0]), Pe_l[1] - s_j * float(j_l[1, 0]))
    j2_tip = (Pe_l[0] + s_j * float(j_l[0, 1]), Pe_l[1] - s_j * float(j_l[1, 1]))
    parts.append(f'  <line x1="{Pe_l[0]:.2f}" y1="{Pe_l[1]:.2f}" x2="{j1_tip[0]:.2f}" y2="{j1_tip[1]:.2f}" stroke="#6d28d9" stroke-width="2.4" marker-end="url(#arrow-purple)"/>')
    parts.append(f'  <line x1="{Pe_l[0]:.2f}" y1="{Pe_l[1]:.2f}" x2="{j2_tip[0]:.2f}" y2="{j2_tip[1]:.2f}" stroke="#0d9488" stroke-width="2.4" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <text x="{j1_tip[0] + 6:.1f}" y="{j1_tip[1] - 12:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#4c1d95">J₁ (⊥ OPₑ)</text>')
    parts.append(f'  <text x="{j2_tip[0] - 8:.1f}" y="{j2_tip[1] + 5:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#0f766e">J₂ (⊥ P₁Pₑ)</text>')

    for pt, r, fill in [(O_l, 5.2, "#ffffff"), (P1_l, 5.0, "#ffffff"), (Pe_l, 5.0, "#6d28d9")]:
        parts.append(f'  <circle cx="{pt[0]:.2f}" cy="{pt[1]:.2f}" r="{r}" fill="{fill}" stroke="#0f172a" stroke-width="2"/>')
    parts.append(f'  <text x="{ox1 - 18:.1f}" y="332" font-size="12" font-weight="600" fill="#334155">O</text>')
    parts.append(f'  <text x="{P1_l[0] + 10:.1f}" y="{P1_l[1] + 18:.1f}" font-size="12" font-weight="600" fill="#334155">P₁</text>')
    parts.append(f'  <text x="{Pe_l[0] + 12:.1f}" y="{Pe_l[1] - 2:.1f}" font-size="12" font-weight="700" fill="#0f172a">Pₑ=[x,y]ᵀ</text>')
    parts.append(f'  <text x="{(O_l[0] + P1_l[0]) / 2 - 14:.1f}" y="{(O_l[1] + P1_l[1]) / 2 - 12:.1f}" font-size="12" font-weight="600" fill="#1e293b">l₁</text>')
    parts.append(f'  <text x="{P1_l[0] - 16:.1f}" y="{(P1_l[1] + Pe_l[1]) / 2 + 8:.1f}" font-size="12" font-weight="600" fill="#1e293b">l₂</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">vₑ = J₁q̇₁ + J₂q̇₂ (逐列叠加单位角速度贡献)</text>')

    # ================= 右面板：第5节数值算例 =================
    ox2, oy2, s2_px = 626.0, 316.0, 410.0
    q_right = np.deg2rad([0.0, 90.0])
    dq_right = np.array([1.0, 2.0])
    F_right = np.array([10.0, 20.0])
    p1_r = np.array([l1 * np.cos(q_right[0]), l1 * np.sin(q_right[0])])
    pe_r = fk_2r(q_right, l1, l2)
    j_r = jacobian_2r(q_right, l1, l2)
    v_r = j_r @ dq_right

    O_r = (ox2, oy2)
    P1_r = _to_px(p1_r, O_r, s2_px)
    Pe_r = _to_px(pe_r, O_r, s2_px)

    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 算例 (q=[0°,90°], q̇=[1,2], F=[10,20])</text>')
    parts.append(f'  <line x1="504" y1="{oy2:.1f}" x2="868" y2="{oy2:.1f}" stroke="#64748b" stroke-width="1.4" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox2:.1f}" y1="342" x2="{ox2:.1f}" y2="72" stroke="#64748b" stroke-width="1.4" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="876" y="{oy2 + 5:.1f}" font-size="12" font-style="italic" fill="#475569">x</text>')
    parts.append(f'  <text x="{ox2 - 16:.1f}" y="78" font-size="12" font-style="italic" fill="#475569">y</text>')
    parts.extend(_ground_hatch(ox2, oy2))

    parts.append(f'  <path d="M {P1_r[0] - 12:.1f} {P1_r[1]:.1f} L {P1_r[0] - 12:.1f} {P1_r[1] - 12:.1f} L {P1_r[0]:.1f} {P1_r[1] - 12:.1f}" fill="none" stroke="#64748b" stroke-width="1.4"/>')
    parts.append(f'  <line x1="{O_r[0]:.2f}" y1="{O_r[1]:.2f}" x2="{P1_r[0]:.2f}" y2="{P1_r[1]:.2f}" stroke="#1e293b" stroke-width="5.5" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{P1_r[0]:.2f}" y1="{P1_r[1]:.2f}" x2="{Pe_r[0]:.2f}" y2="{Pe_r[1]:.2f}" stroke="#334155" stroke-width="4.5" stroke-linecap="round"/>')

    v_scale = 165.0
    f_scale = 4.6
    v_tip = (Pe_r[0] + v_scale * float(v_r[0]), Pe_r[1] - v_scale * float(v_r[1]))
    f_tip = (Pe_r[0] + f_scale * float(F_right[0]), Pe_r[1] - f_scale * float(F_right[1]))

    parts.append(f'  <line x1="{Pe_r[0]:.2f}" y1="{Pe_r[1]:.2f}" x2="{v_tip[0]:.2f}" y2="{v_tip[1]:.2f}" stroke="#2563eb" stroke-width="2.8" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <line x1="{Pe_r[0]:.2f}" y1="{Pe_r[1]:.2f}" x2="{f_tip[0]:.2f}" y2="{f_tip[1]:.2f}" stroke="#d97706" stroke-width="2.8" marker-end="url(#arrow-amber)"/>')

    uv = np.array([v_tip[0] - Pe_r[0], v_tip[1] - Pe_r[1]])
    uv = uv / np.linalg.norm(uv) * 14.0
    uf = np.array([f_tip[0] - Pe_r[0], f_tip[1] - Pe_r[1]])
    uf = uf / np.linalg.norm(uf) * 14.0
    ra1 = (Pe_r[0] + uv[0], Pe_r[1] + uv[1])
    ra2 = (Pe_r[0] + uv[0] + uf[0], Pe_r[1] + uv[1] + uf[1])
    ra3 = (Pe_r[0] + uf[0], Pe_r[1] + uf[1])
    parts.append(f'  <path d="M {ra1[0]:.2f} {ra1[1]:.2f} L {ra2[0]:.2f} {ra2[1]:.2f} L {ra3[0]:.2f} {ra3[1]:.2f}" fill="none" stroke="#6d28d9" stroke-width="1.5"/>')

    for pt, r, fill in [(O_r, 5.2, "#ffffff"), (P1_r, 5.0, "#ffffff"), (Pe_r, 5.0, "#0f172a")]:
        parts.append(f'  <circle cx="{pt[0]:.2f}" cy="{pt[1]:.2f}" r="{r}" fill="{fill}" stroke="#0f172a" stroke-width="2"/>')

    parts.append('  <text x="606" y="332" font-size="12" font-weight="600" fill="#334155">O</text>')
    parts.append(f'  <text x="{P1_r[0] + 10:.1f}" y="{P1_r[1] + 20:.1f}" font-size="12" font-weight="600" fill="#334155">P₁</text>')
    parts.append('  <text x="688" y="304" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">l₁=0.3 m</text>')
    parts.append(f'  <text x="{P1_r[0] + 12:.1f}" y="278" font-size="12" font-weight="600" fill="#1e293b">l₂=0.2 m</text>')
    parts.append(f'  <text x="{Pe_r[0] + 12:.1f}" y="{Pe_r[1] + 6:.1f}" font-size="12" font-weight="700" fill="#0f172a">Pₑ(0.3,0.2)</text>')

    parts.append(f'  <text x="{v_tip[0] + 6:.1f}" y="{v_tip[1] - 14:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">v=[-0.6,0.3]ᵀ m/s</text>')
    parts.append(f'  <text x="{f_tip[0] + 4:.1f}" y="{f_tip[1] - 12:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">F=[10,20]ᵀ N</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">F⊥v ⇒ Fᵀv=0 W；τ=JᵀF=[4,-2]ᵀ N·m</text>')

    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">速度前向映射 v = Jq̇ 与静力转置对偶 τ = JᵀF 严格满足瞬时功率守恒</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_ellipsoid_svg() -> str:
    l1, l2 = 0.3, 0.2
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    s_pos = 345.0
    s_ell = 165.0
    t_vals = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)

    # ================= 左面板：常规满秩构型 (q1=25°, q2=85°) =================
    ox1, oy1 = 172.0, 308.0
    q_norm = np.deg2rad([25.0, 85.0])
    p1_n = np.array([l1 * np.cos(q_norm[0]), l1 * np.sin(q_norm[0])])
    pe_n = fk_2r(q_norm, l1, l2)
    j_n = jacobian_2r(q_norm, l1, l2)
    u_n, s_n, _ = np.linalg.svd(j_n)
    kappa_n = s_n[0] / s_n[1]
    w_n = s_n[0] * s_n[1]

    O_n = (ox1, oy1)
    P1_n = _to_px(p1_n, O_n, s_pos)
    Pe_n = _to_px(pe_n, O_n, s_pos)

    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 满秩常规构型 (q₁=25°, q₂=85°)</text>')
    parts.append(f'  <line x1="100" y1="{oy1:.1f}" x2="398" y2="{oy1:.1f}" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox1:.1f}" y1="334" x2="{ox1:.1f}" y2="76" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.extend(_ground_hatch(ox1, oy1))

    ell_pts = []
    for t in t_vals:
        v = j_n @ np.array([math.cos(t), math.sin(t)])
        px = Pe_n[0] + s_ell * float(v[0])
        py = Pe_n[1] - s_ell * float(v[1])
        ell_pts.append(f"{px:.2f},{py:.2f}")
    parts.append(f'  <polygon points="{" ".join(ell_pts)}" fill="#6d28d9" fill-opacity="0.10" stroke="#6d28d9" stroke-width="2.2"/>')

    parts.append(f'  <line x1="{O_n[0]:.2f}" y1="{O_n[1]:.2f}" x2="{P1_n[0]:.2f}" y2="{P1_n[1]:.2f}" stroke="#1e293b" stroke-width="5.2" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{P1_n[0]:.2f}" y1="{P1_n[1]:.2f}" x2="{Pe_n[0]:.2f}" y2="{Pe_n[1]:.2f}" stroke="#334155" stroke-width="4.2" stroke-linecap="round"/>')

    u1_vec = u_n[:, 0] * s_n[0] * s_ell
    u2_vec = u_n[:, 1] * s_n[1] * s_ell
    ax1_tip = (Pe_n[0] + float(u1_vec[0]), Pe_n[1] - float(u1_vec[1]))
    ax1_opp = (Pe_n[0] - float(u1_vec[0]), Pe_n[1] + float(u1_vec[1]))
    ax2_tip = (Pe_n[0] + float(u2_vec[0]), Pe_n[1] - float(u2_vec[1]))
    ax2_opp = (Pe_n[0] - float(u2_vec[0]), Pe_n[1] + float(u2_vec[1]))

    parts.append(f'  <line x1="{ax1_opp[0]:.2f}" y1="{ax1_opp[1]:.2f}" x2="{ax1_tip[0]:.2f}" y2="{ax1_tip[1]:.2f}" stroke="#6d28d9" stroke-width="1.6" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{ax2_opp[0]:.2f}" y1="{ax2_opp[1]:.2f}" x2="{ax2_tip[0]:.2f}" y2="{ax2_tip[1]:.2f}" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{Pe_n[0]:.2f}" y1="{Pe_n[1]:.2f}" x2="{ax1_tip[0]:.2f}" y2="{ax1_tip[1]:.2f}" stroke="#6d28d9" stroke-width="2.4" marker-end="url(#arrow-purple)"/>')
    parts.append(f'  <line x1="{Pe_n[0]:.2f}" y1="{Pe_n[1]:.2f}" x2="{ax2_tip[0]:.2f}" y2="{ax2_tip[1]:.2f}" stroke="#0d9488" stroke-width="2.4" marker-end="url(#arrow-teal)"/>')

    parts.append(f'  <text x="{ax1_tip[0] - 8:.1f}" y="{ax1_tip[1] - 8:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#4c1d95">σ₁u₁</text>')
    parts.append(f'  <text x="{ax2_tip[0] + 10:.1f}" y="{ax2_tip[1] - 6:.1f}" font-size="12" font-weight="700" fill="#0f766e">σ₂u₂</text>')

    for pt, r, fill in [(O_n, 5.0, "#ffffff"), (P1_n, 4.8, "#ffffff"), (Pe_n, 4.8, "#6d28d9")]:
        parts.append(f'  <circle cx="{pt[0]:.2f}" cy="{pt[1]:.2f}" r="{r}" fill="{fill}" stroke="#0f172a" stroke-width="2"/>')

    parts.append(
        f'  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">'
        f'σ₁={s_n[0]:.3f}, σ₂={s_n[1]:.3f}, κ={kappa_n:.2f}, w={w_n:.4f}</text>'
    )

    # ================= 右面板：边界奇异构型 (q1=30°, q2=0°) =================
    ox2, oy2 = 532.0, 308.0
    q_sing = np.deg2rad([30.0, 0.0])
    p1_s = np.array([l1 * np.cos(q_sing[0]), l1 * np.sin(q_sing[0])])
    pe_s = fk_2r(q_sing, l1, l2)
    j_s = jacobian_2r(q_sing, l1, l2)
    u_s, s_s, _ = np.linalg.svd(j_s)

    O_s = (ox2, oy2)
    P1_s = _to_px(p1_s, O_s, s_pos)
    Pe_s = _to_px(pe_s, O_s, s_pos)

    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 边界奇异构型 (q₁=30°, q₂=0°)</text>')
    parts.append(f'  <line x1="490" y1="{oy2:.1f}" x2="868" y2="{oy2:.1f}" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{ox2:.1f}" y1="334" x2="{ox2:.1f}" y2="76" stroke="#64748b" stroke-width="1.3" marker-end="url(#arrow-gray)"/>')
    parts.extend(_ground_hatch(ox2, oy2))

    parts.append(f'  <line x1="{O_s[0]:.2f}" y1="{O_s[1]:.2f}" x2="{P1_s[0]:.2f}" y2="{P1_s[1]:.2f}" stroke="#1e293b" stroke-width="5.2" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{P1_s[0]:.2f}" y1="{P1_s[1]:.2f}" x2="{Pe_s[0]:.2f}" y2="{Pe_s[1]:.2f}" stroke="#475569" stroke-width="4.2" stroke-linecap="round"/>')

    u1s_vec = u_s[:, 0] * s_s[0] * s_ell
    s1_pos = (Pe_s[0] + float(u1s_vec[0]), Pe_s[1] - float(u1s_vec[1]))
    s1_neg = (Pe_s[0] - float(u1s_vec[0]), Pe_s[1] + float(u1s_vec[1]))
    parts.append(f'  <line x1="{s1_neg[0]:.2f}" y1="{s1_neg[1]:.2f}" x2="{s1_pos[0]:.2f}" y2="{s1_pos[1]:.2f}" stroke="#2563eb" stroke-width="3.2"/>')
    parts.append(f'  <line x1="{Pe_s[0]:.2f}" y1="{Pe_s[1]:.2f}" x2="{s1_pos[0]:.2f}" y2="{s1_pos[1]:.2f}" stroke="#2563eb" stroke-width="2.4" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <line x1="{Pe_s[0]:.2f}" y1="{Pe_s[1]:.2f}" x2="{s1_neg[0]:.2f}" y2="{s1_neg[1]:.2f}" stroke="#2563eb" stroke-width="2.4" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <text x="{s1_pos[0]:.1f}" y="{s1_pos[1] - 10:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">σ₁u₁ (仅切向)</text>')

    rad_len = 84.0
    rad_tip = (Pe_s[0] + rad_len * float(u_s[0, 1]), Pe_s[1] - rad_len * float(u_s[1, 1]))
    parts.append(f'  <line x1="{Pe_s[0]:.2f}" y1="{Pe_s[1]:.2f}" x2="{rad_tip[0]:.2f}" y2="{rad_tip[1]:.2f}" stroke="#d97706" stroke-width="2.0" stroke-dasharray="5,4" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <text x="{rad_tip[0] + 6:.1f}" y="{rad_tip[1] - 12:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">u₂ (σ₂=0)</text>')
    parts.append(f'  <text x="{rad_tip[0] + 8:.1f}" y="{Pe_s[1] + 24:.1f}" text-anchor="middle" font-size="12" fill="#92400e">径向速度=0 / 可承静力</text>')

    for pt, r, fill in [(O_s, 5.0, "#ffffff"), (P1_s, 4.8, "#ffffff"), (Pe_s, 5.0, "#d97706")]:
        parts.append(f'  <circle cx="{pt[0]:.2f}" cy="{pt[1]:.2f}" r="{r}" fill="{fill}" stroke="#0f172a" stroke-width="2"/>')

    parts.append(
        f'  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#92400e">'
        f'σ₁={s_s[0]:.3f}, σ₂=0.000, κ=∞, w=det(J)=0</text>'
    )

    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">奇异构型处可操作度椭圆压扁为线段，沿零奇异方向失去速度输出能力</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        FIG_DIR / "2r_jacobian_geometry.svg": build_geometry_svg(),
        FIG_DIR / "2r_singularity_ellipsoid.svg": build_ellipsoid_svg(),
    }
    for path, svg_text in outputs.items():
        path.write_text(svg_text + "\n", encoding="utf-8")
        ET.parse(path)
        print(f"[生成并校验通过] {path.relative_to(ROOT_DIR)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
