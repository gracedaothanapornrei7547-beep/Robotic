"""生成第 6 章《运动规划与轨迹生成》全部 14 张高精度矢量图（plan_*.svg）。

遵循 robotics-kb-authoring 规范：
- 统一 920x440 画布，柔和外框与白色内嵌绘图区卡片，适配浅色/深色主题
- 全图所有 <text> 显式声明 font-size >= 12px，0 重叠，0 越界，0 跨中线
- 所有曲线、样条、S 曲线、SLERP 角速度与 Stanley 闭环轨迹均由 NumPy/SciPy 精确数值计算
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent.parent
FIG_DIR = ROOT_DIR / "docs" / "assets" / "figures"

FONT_FAMILY = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"


def _defs() -> str:
    markers = [
        ("arr-gray", "#64748b"),
        ("arr-blue", "#2563eb"),
        ("arr-purple", "#6d28d9"),
        ("arr-teal", "#0d9488"),
        ("arr-amber", "#d97706"),
        ("arr-red", "#dc2626"),
        ("arr-dark", "#334155"),
    ]
    lines = ["  <defs>"]
    for mid, col in markers:
        lines.append(
            f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
            f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{col}"/></marker>'
        )
    lines.append("  </defs>")
    return "\n".join(lines)


def _dual_header(title_l: str, title_r: str, footer: str) -> tuple[list[str], str]:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" '
        f'style="font-family: {FONT_FAMILY};">',
        _defs(),
        '  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <rect x="18" y="44" width="428" height="352" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
        '  <rect x="474" y="44" width="428" height="352" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
        '  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
        f'  <text x="232" y="30" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">{title_l}</text>',
        f'  <text x="688" y="30" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">{title_r}</text>',
    ]
    foot = (
        f'  <rect x="18" y="405" width="884" height="24" rx="6" fill="#f1f5f9" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'  <text x="460" y="422" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{footer}</text>\n'
        f'</svg>'
    )
    return parts, foot


def _single_header(title: str, footer: str) -> tuple[list[str], str]:
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" '
        f'style="font-family: {FONT_FAMILY};">',
        _defs(),
        '  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <rect x="18" y="44" width="884" height="352" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>',
        f'  <text x="460" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">{title}</text>',
    ]
    foot = (
        f'  <rect x="18" y="405" width="884" height="24" rx="6" fill="#f1f5f9" stroke="#e2e8f0" stroke-width="1"/>\n'
        f'  <text x="460" y="422" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">{footer}</text>\n'
        f'</svg>'
    )
    return parts, foot


def _poly(xs: np.ndarray, ys: np.ndarray, mx, my, ymin: float, ymax: float) -> str:
    pad = 0.03 * (ymax - ymin)
    return " ".join(
        f"{mx(float(x)):.1f},{my(float(np.clip(y, ymin - pad, ymax + pad))):.1f}"
        for x, y in zip(xs, ys)
    )


def _eval_scurve(ts: np.ndarray, jm: float, tj: float, tb: float, tc: float) -> tuple[np.ndarray, np.ndarray]:
    durs = [tj, tb, tj, tc, tj, tb, tj]
    js = [jm, 0.0, -jm, 0.0, -jm, 0.0, jm]
    vs = np.zeros_like(ts)
    accs = np.zeros_like(ts)
    for idx, t in enumerate(ts):
        v, a, rem = 0.0, 0.0, float(t)
        for dt_s, j_s in zip(durs, js):
            if rem <= dt_s + 1e-12:
                dt = max(0.0, rem)
                vs[idx] = v + a * dt + 0.5 * j_s * dt * dt
                accs[idx] = a + j_s * dt
                break
            v = v + a * dt_s + 0.5 * j_s * dt_s * dt_s
            a = a + j_s * dt_s
            rem -= dt_s
    return vs, accs


# ===========================================================================
# 1. plan_move_jlc_geometry.svg
# ===========================================================================
def fig_move_jlc_geometry() -> str:
    parts, foot = _dual_header(
        "1. MoveJ / MoveL / MoveC 末端路径特征对比",
        "2. MoveC 三点定圆算例 (r = 0.1 m 水平半圆弧)",
        "MoveJ 避开奇异但末端走曲线；MoveL/MoveC 严控末端几何，但匀速直线下关节加速度仍非零",
    )

    # Left panel: three path types from p0 to pf
    p0x, p0y = 66, 290
    pfx, pfy = 398, 290
    # Subtle reference baseline grid
    for yy in [110, 170, 230, 290]:
        parts.append(f'  <line x1="42" y1="{yy}" x2="424" y2="{yy}" stroke="#f1f5f9" stroke-width="1"/>')

    # MoveJ curve (cubic bezier)
    parts.append(f'  <path d="M {p0x} {p0y} C 130 100, 310 85, {pfx} {pfy}" fill="none" stroke="#d97706" stroke-width="2.6" stroke-dasharray="7,4"/>')
    parts.append('  <rect x="108" y="88" width="248" height="24" rx="5" fill="#fef3c7" stroke="#f59e0b" stroke-width="1"/>')
    parts.append('  <text x="232" y="105" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">MoveJ：关节线性插值（末端走弧线）</text>')

    # MoveC arc (quadratic)
    parts.append(f'  <path d="M {p0x} {p0y} Q 232 135 {pfx} {pfy}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')
    parts.append('  <circle cx="232" cy="212.5" r="4.5" fill="#0d9488"/>')
    parts.append('  <rect x="148" y="176" width="168" height="24" rx="5" fill="#f0fdfa" stroke="#0d9488" stroke-width="1"/>')
    parts.append('  <text x="232" y="193" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">MoveC：三点定圆弧</text>')

    # MoveL line
    parts.append(f'  <line x1="{p0x}" y1="{p0y}" x2="{pfx}" y2="{pfy}" stroke="#2563eb" stroke-width="2.8"/>')
    parts.append('  <rect x="128" y="256" width="208" height="24" rx="5" fill="#eff6ff" stroke="#2563eb" stroke-width="1"/>')
    parts.append('  <text x="232" y="273" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">MoveL：笛卡尔直线（需防奇异）</text>')

    # Start & end dots
    parts.append(f'  <circle cx="{p0x}" cy="{p0y}" r="5.5" fill="#0f172a"/>')
    parts.append(f'  <text x="{p0x}" y="314" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">p₀ (起点)</text>')
    parts.append(f'  <circle cx="{pfx}" cy="{pfy}" r="5.5" fill="#0f172a"/>')
    parts.append(f'  <text x="{pfx}" y="314" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">p_f (终点)</text>')

    # Note card at bottom of left panel
    parts.append('  <rect x="38" y="340" width="388" height="42" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1"/>')
    parts.append('  <text x="232" y="357" text-anchor="middle" font-size="12" font-weight="600" fill="#4c1d95">即使末端严格匀速直线 (ẍ = 0)，因 J̇(q,q̇) ≠ 0</text>')
    parts.append('  <text x="232" y="375" text-anchor="middle" font-size="12" fill="#4c1d95">关节加速度 q̈ = J⁻¹(-J̇ q̇) 依然非零</text>')

    # Right panel: exact semicircle r=0.1m around c=(0.3, 0, 0.3)
    cx, cy, rad = 688.0, 276.0, 122.0
    th = np.linspace(0.0, math.pi, 80)
    arc_pts = " ".join(f"{cx + rad * math.cos(t):.1f},{cy - rad * math.sin(t):.1f}" for t in th)

    # Coordinate axes
    parts.append(f'  <line x1="516" y1="{cy:.1f}" x2="862" y2="{cy:.1f}" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="322" x2="{cx:.1f}" y2="104" stroke="#94a3b8" stroke-width="1.3" marker-end="url(#arr-dark)"/>')
    parts.append('  <text x="868" y="280" font-size="12" font-weight="600" fill="#475569">x</text>')
    parts.append('  <text x="698" y="106" font-size="12" font-weight="600" fill="#475569">y</text>')

    # Semicircle arc
    parts.append(f'  <polyline points="{arc_pts}" fill="none" stroke="#0d9488" stroke-width="3.0"/>')
    # Basis vectors u, v
    parts.append(f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx+rad-8:.1f}" y2="{cy:.1f}" stroke="#2563eb" stroke-width="2.4" marker-end="url(#arr-blue)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{cy-rad+8:.1f}" stroke="#6d28d9" stroke-width="2.4" marker-end="url(#arr-purple)"/>')
    parts.append(f'  <text x="{cx+60:.1f}" y="{cy-10:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#2563eb">u (起点基)</text>')
    parts.append(f'  <text x="{cx-48:.1f}" y="{cy-60:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#6d28d9">v = n × u</text>')

    # Key points c, p1, p2, p3
    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#0f172a"/>')
    parts.append(f'  <text x="{cx:.1f}" y="{cy+22:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">c (0.3, 0, 0.3)</text>')

    parts.append(f'  <circle cx="{cx+rad:.1f}" cy="{cy:.1f}" r="5" fill="#0d9488"/>')
    parts.append(f'  <text x="{cx+rad:.1f}" y="{cy+22:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">p₁ (0.4, 0)</text>')

    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy-rad:.1f}" r="5" fill="#0d9488"/>')
    parts.append(f'  <text x="{cx+12:.1f}" y="{cy-rad-10:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#0f766e">p₂ (0.3, 0.1)  θ₂=π/2</text>')

    parts.append(f'  <circle cx="{cx-rad:.1f}" cy="{cy:.1f}" r="5" fill="#0d9488"/>')
    parts.append(f'  <text x="{cx-rad:.1f}" y="{cy+22:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">p₃ (0.2, 0)</text>')

    # Formula card at bottom of right panel
    parts.append('  <rect x="494" y="340" width="388" height="42" rx="6" fill="#f0fdfa" stroke="#0d9488" stroke-width="1"/>')
    parts.append('  <text x="688" y="357" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">θ₂ = π/2，θ₃ = π，取 θ(s) = s·θ₃ 必经 p₂</text>')
    parts.append('  <text x="688" y="375" text-anchor="middle" font-size="12" fill="#0f766e">共线判据：‖(p₂-p₁)×(p₃-p₁)‖ &lt; 10⁻⁶ 退化为 MoveL</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 2. plan_spline_vs_runge.svg
# ===========================================================================
def fig_spline_vs_runge() -> str:
    parts, foot = _dual_header(
        "1. 多航点：分段 C² 三次样条 vs 全局高次多项式",
        "2. 三航点手算算例衔接处加速度验证 (t₁ = 1.0 s)",
        "多航点严禁构造全局高次插值（龙格振荡）；分段 C² 三次样条 O(N) 追赶求解且加速度无缝衔接",
    )

    # Left panel: Runge phenomenon vs CubicSpline on 9 waypoints of 1/(1+25x^2)
    x_nodes = np.linspace(-1.0, 1.0, 9)
    y_nodes = 1.0 / (1.0 + 25.0 * x_nodes**2)
    xs = np.linspace(-1.0, 1.0, 220)
    poly_coeffs = np.polyfit(x_nodes, y_nodes, len(x_nodes) - 1)
    y_runge = np.polyval(poly_coeffs, xs)
    cs_runge = CubicSpline(x_nodes, y_nodes, bc_type="clamped")
    y_spl = cs_runge(xs)

    lx0, ly0, lw, lh = 68.0, 324.0, 356.0, 234.0
    mx_l = lambda x: lx0 + (x + 1.0) / 2.0 * lw
    my_l = lambda y: ly0 - (y - (-0.45)) / (1.45 - (-0.45)) * lh

    for yv in [-0.4, 0.0, 0.5, 1.0, 1.4]:
        yy = my_l(yv)
        col = "#94a3b8" if yv == 0.0 else "#f1f5f9"
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{yv:g}</text>')
    for xv in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        xx = mx_l(xv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{xv:g}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{lx0+8:.1f}" y="{ly0-lh-10:.1f}" font-size="12" font-weight="600" fill="#334155">位置 q</text>')
    parts.append(f'  <text x="{lx0+lw:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">归一化时间</text>')

    parts.append(f'  <polyline points="{_poly(xs, y_runge, mx_l, my_l, -0.45, 1.45)}" fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_poly(xs, y_spl, mx_l, my_l, -0.45, 1.45)}" fill="none" stroke="#0d9488" stroke-width="2.6"/>')
    for xn, yn in zip(x_nodes, y_nodes):
        parts.append(f'  <circle cx="{mx_l(xn):.1f}" cy="{my_l(yn):.1f}" r="3.6" fill="#0f172a"/>')

    # Legend left
    parts.append('  <rect x="82" y="64" width="166" height="48" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>')
    parts.append('  <line x1="92" y1="80" x2="116" y2="80" stroke="#0d9488" stroke-width="2.6"/>')
    parts.append('  <text x="122" y="84" font-size="12" font-weight="600" fill="#0f766e">分段 C² 三次样条</text>')
    parts.append('  <line x1="92" y1="100" x2="116" y2="100" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append('  <text x="122" y="104" font-size="12" font-weight="600" fill="#dc2626">8 次全局多项式</text>')
    parts.append('  <text x="394" y="128" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">边缘剧烈甩尾</text>')

    # Right panel: 3-waypoint worked example acceleration & velocity
    # (0,0) -> (1.0, 30) -> (2.5, 90), v0=v2=0, v1=51 deg/s
    t1 = np.linspace(0.0, 1.0, 100)
    t2 = np.linspace(1.0, 2.5, 150)
    # Seg 1: a0=0, a1=0, a2=39, a3=-9 -> acc = 78 - 54 t
    a_seg1 = 78.0 - 54.0 * t1
    # Seg 2: tau = t-1, h=1.5, dq=60, v0=51, vf=0 -> a2 = 3*60/2.25 - 2*51/1.5 = 80 - 68 = 12; a3 = -2*60/3.375 + 51/2.25 = -35.5556 + 22.6667 = -12.8889
    tau2 = t2 - 1.0
    a_seg2 = 24.0 - 77.3333333 * tau2

    rx0, ry0, rw, rh = 532.0, 324.0, 348.0, 234.0
    mx_r = lambda t: rx0 + (t / 2.6) * rw
    my_r = lambda a: ry0 - (a - (-110.0)) / (100.0 - (-110.0)) * rh

    for av in [-100, -50, 0, 24, 80]:
        yy = my_r(av)
        col = "#94a3b8" if av == 0 else ("#c4b5fd" if av == 24 else "#f1f5f9")
        dash = ' stroke-dasharray="4,3"' if av == 24 else ""
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        parts.append(f'  <text x="{rx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{av}</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        xx = mx_r(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:g}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{rx0+8:.1f}" y="{ry0-rh-10:.1f}" font-size="12" font-weight="600" fill="#334155">加速度 q̈ (°/s²)</text>')
    parts.append(f'  <text x="{rx0+rw:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">时间 t (s)</text>')

    # Segment boundary line t1 = 1.0
    x10 = mx_r(1.0)
    parts.append(f'  <line x1="{x10:.1f}" y1="{ry0:.1f}" x2="{x10:.1f}" y2="{ry0-rh:.1f}" stroke="#6d28d9" stroke-width="1.3" stroke-dasharray="4,4"/>')

    parts.append(f'  <polyline points="{_poly(t1, a_seg1, mx_r, my_r, -110, 100)}" fill="none" stroke="#2563eb" stroke-width="2.8"/>')
    parts.append(f'  <polyline points="{_poly(t2, a_seg2, mx_r, my_r, -110, 100)}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')
    parts.append(f'  <circle cx="{x10:.1f}" cy="{my_r(24.0):.1f}" r="5" fill="#6d28d9"/>')

    parts.append('  <rect x="678" y="66" width="194" height="52" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1"/>')
    parts.append('  <text x="775" y="84" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">t₁ = 1.0 s 无缝衔接</text>')
    parts.append('  <text x="775" y="104" text-anchor="middle" font-size="12" fill="#4c1d95">左末 = 右初 = 24.0°/s²</text>')

    parts.append('  <text x="598" y="132" text-anchor="middle" font-size="12" font-weight="600" fill="#2563eb">第 1 段</text>')
    parts.append('  <text x="780" y="232" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">第 2 段</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 3. plan_cubic_vs_quintic_acc.svg
# ===========================================================================
def fig_cubic_vs_quintic_acc() -> str:
    parts, foot = _dual_header(
        "1. 归一化速度 s'(r) 对比（中点峰速 +25%）",
        "2. 归一化加速度 s''(r) 对比（端加阶跃 vs 归零）",
        "五次多项式以同周期峰速 +25% 与加速度能耗 +42.9% 为代价，彻底消除起止端点加速度阶跃",
    )

    r = np.linspace(0.0, 1.0, 200)
    v3 = 6.0 * r - 6.0 * r**2
    v5 = 30.0 * r**2 - 60.0 * r**3 + 30.0 * r**4
    a3 = 6.0 - 12.0 * r
    a5 = 60.0 * r - 180.0 * r**2 + 120.0 * r**3

    # Left panel: Velocity
    lx0, ly0, lw, lh = 68.0, 326.0, 356.0, 234.0
    mx_l = lambda rv: lx0 + rv * lw
    my_l = lambda vv: ly0 - (vv / 2.15) * lh

    for vv in [0.0, 0.5, 1.0, 1.5, 1.875]:
        yy = my_l(vv)
        dash = ' stroke-dasharray="4,3"' if vv in (1.5, 1.875) else ""
        col = "#cbd5e1" if vv in (1.5, 1.875) else "#f1f5f9"
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"{dash}/>')
        parts.append(f'  <text x="{lx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{vv:g}</text>')
    for rv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = mx_l(rv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{rv:g}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{lx0+8:.1f}" y="{ly0-lh-10:.1f}" font-size="12" font-weight="600" fill="#334155">s\'(r) = v·T / D</text>')
    parts.append(f'  <text x="{lx0+lw:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">归一化时间 r = t / T</text>')

    parts.append(f'  <polyline points="{_poly(r, v3, mx_l, my_l, 0, 2.15)}" fill="none" stroke="#d97706" stroke-width="2.4" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_poly(r, v5, mx_l, my_l, 0, 2.15)}" fill="none" stroke="#6d28d9" stroke-width="2.8"/>')
    parts.append(f'  <circle cx="{mx_l(0.5):.1f}" cy="{my_l(1.875):.1f}" r="4.5" fill="#6d28d9"/>')
    parts.append(f'  <circle cx="{mx_l(0.5):.1f}" cy="{my_l(1.5):.1f}" r="4" fill="#d97706"/>')

    parts.append(f'  <text x="{mx_l(0.5)+10:.1f}" y="{my_l(1.875)-6:.1f}" font-size="12" font-weight="700" fill="#6d28d9">五次峰速 1.875 (+25%)</text>')
    parts.append(f'  <text x="{mx_l(0.5)+12:.1f}" y="{my_l(1.5)+14:.1f}" font-size="12" font-weight="600" fill="#b45309">三次峰速 1.500</text>')

    # Right panel: Acceleration
    rx0, ry0, rw, rh = 532.0, 326.0, 348.0, 234.0
    mx_r = lambda rv: rx0 + rv * rw
    my_r = lambda av: ry0 - (av - (-7.2)) / (7.2 - (-7.2)) * rh

    for av in [-6, -3, 0, 3, 6]:
        yy = my_r(av)
        col = "#94a3b8" if av == 0 else "#f1f5f9"
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{av:+d}</text>')
    for rv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = mx_r(rv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{rv:g}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{rx0+8:.1f}" y="{ry0-rh-10:.1f}" font-size="12" font-weight="600" fill="#334155">s\'\'(r) = a·T² / D</text>')
    parts.append(f'  <text x="{rx0+rw:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">归一化时间 r = t / T</text>')

    parts.append(f'  <polyline points="{_poly(r, a3, mx_r, my_r, -7.2, 7.2)}" fill="none" stroke="#d97706" stroke-width="2.4" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_poly(r, a5, mx_r, my_r, -7.2, 7.2)}" fill="none" stroke="#6d28d9" stroke-width="2.8"/>')

    # Endpoints & peaks
    parts.append(f'  <circle cx="{mx_r(0.0):.1f}" cy="{my_r(6.0):.1f}" r="4.5" fill="#d97706"/>')
    parts.append(f'  <circle cx="{mx_r(0.2113):.1f}" cy="{my_r(5.7735):.1f}" r="4.5" fill="#6d28d9"/>')
    parts.append(f'  <circle cx="{mx_r(0.0):.1f}" cy="{my_r(0.0):.1f}" r="4.2" fill="#0d9488"/>')

    parts.append(f'  <text x="{mx_r(0.04):.1f}" y="{my_r(6.5):.1f}" font-size="12" font-weight="700" fill="#b45309">三次端点阶跃 +6</text>')
    parts.append(f'  <text x="{mx_r(0.32):.1f}" y="{my_r(5.3):.1f}" font-size="12" font-weight="700" fill="#6d28d9">五次峰加 ±5.774</text>')
    parts.append(f'  <text x="{mx_r(0.05):.1f}" y="{my_r(-1.2):.1f}" font-size="12" font-weight="600" fill="#0f766e">五次端点归零 (C²)</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 4. plan_poly_t2_vs_tmin.svg
# ===========================================================================
def fig_poly_t2_vs_tmin() -> str:
    parts, foot = _dual_header(
        "1. 强行指定 T = 2.0 s（五次/三次双超限）",
        "2. 反算最短安全周期 T_min 后的速度剖面",
        "多项式无内建限幅：必须先按 (v_m, a_m, j_m) 反算 T_min；五次仅中点触顶导致耗时达 2.8125 s",
    )

    D = 90.0
    t2 = np.linspace(0.0, 2.0, 180)
    r2 = t2 / 2.0
    v3_2 = (D / 2.0) * (6.0 * r2 - 6.0 * r2**2)
    v5_2 = (D / 2.0) * (30.0 * r2**2 - 60.0 * r2**3 + 30.0 * r2**4)

    # Left panel
    lx0, ly0, lw, lh = 68.0, 326.0, 356.0, 234.0
    mx_l = lambda t: lx0 + (t / 2.15) * lw
    my_l = lambda v: ly0 - (v / 95.0) * lh

    for vv in [0, 30, 60, 90]:
        yy = my_l(vv)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{vv}</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0]:
        xx = mx_l(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:g}</text>')

    # Limit band above 60
    y60 = my_l(60.0)
    parts.append(f'  <rect x="{lx0:.1f}" y="{ly0-lh:.1f}" width="{lw:.1f}" height="{y60-(ly0-lh):.1f}" fill="#fef2f2" fill-opacity="0.75"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{y60:.1f}" x2="{lx0+lw:.1f}" y2="{y60:.1f}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{lx0+lw-4:.1f}" y="{y60-6:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">上限 v_m = 60°/s</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{lx0+8:.1f}" y="{ly0-lh-10:.1f}" font-size="12" font-weight="600" fill="#334155">速度 (°/s)</text>')
    parts.append(f'  <text x="{lx0+lw:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">t (s)</text>')

    parts.append(f'  <polyline points="{_poly(t2, v3_2, mx_l, my_l, 0, 95)}" fill="none" stroke="#d97706" stroke-width="2.4" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_poly(t2, v5_2, mx_l, my_l, 0, 95)}" fill="none" stroke="#dc2626" stroke-width="2.8"/>')
    parts.append(f'  <circle cx="{mx_l(1.0):.1f}" cy="{my_l(84.375):.1f}" r="4.5" fill="#dc2626"/>')
    parts.append(f'  <text x="{mx_l(1.0)+8:.1f}" y="{my_l(84.375)+4:.1f}" font-size="12" font-weight="700" fill="#dc2626">五次 84.4 (+40.6%)</text>')
    parts.append(f'  <circle cx="{mx_l(1.0):.1f}" cy="{my_l(67.5):.1f}" r="4" fill="#d97706"/>')
    parts.append(f'  <text x="{mx_l(1.0)+8:.1f}" y="{my_l(67.5)+4:.1f}" font-size="12" font-weight="600" fill="#b45309">三次 67.5</text>')

    # Right panel: safe T_min curves vs S-curve
    rx0, ry0, rw, rh = 532.0, 326.0, 348.0, 234.0
    mx_r = lambda t: rx0 + (t / 3.0) * rw
    my_r = lambda v: ry0 - (v / 75.0) * rh

    for vv in [0, 20, 40, 60]:
        yy = my_r(vv)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{vv}</text>')
    for tv in [0.0, 0.75, 1.5, 2.25, 2.81]:
        xx = mx_r(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:g}</text>')

    y60r = my_r(60.0)
    parts.append(f'  <line x1="{rx0:.1f}" y1="{y60r:.1f}" x2="{rx0+rw:.1f}" y2="{y60r:.1f}" stroke="#64748b" stroke-width="1.3" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{rx0+rw-4:.1f}" y="{y60r-6:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#475569">v_m = 60°/s</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{rx0+8:.1f}" y="{ry0-rh-10:.1f}" font-size="12" font-weight="600" fill="#334155">速度 (°/s)</text>')
    parts.append(f'  <text x="{rx0+rw:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">t (s)</text>')

    t3s = np.linspace(0.0, 2.25, 160)
    r3s = t3s / 2.25
    v3s = (D / 2.25) * (6.0 * r3s - 6.0 * r3s**2)
    t5s = np.linspace(0.0, 2.8125, 180)
    r5s = t5s / 2.8125
    v5s = (D / 2.8125) * (30.0 * r5s**2 - 60.0 * r5s**3 + 30.0 * r5s**4)
    tsc = np.linspace(0.0, 2.25, 180)
    vsc, _ = _eval_scurve(tsc, 480.0, 0.25, 0.25, 0.75)

    parts.append(f'  <polyline points="{_poly(tsc, vsc, mx_r, my_r, 0, 75)}" fill="none" stroke="#0d9488" stroke-width="2.6"/>')
    parts.append(f'  <polyline points="{_poly(t3s, v3s, mx_r, my_r, 0, 75)}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_poly(t5s, v5s, mx_r, my_r, 0, 75)}" fill="none" stroke="#6d28d9" stroke-width="2.6"/>')

    # Legend right bottom-center inside open area
    parts.append('  <rect x="612" y="232" width="186" height="68" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>')
    for idx, (col, dash, txt) in enumerate([
        ("#0d9488", "", "7段S曲线 (T=2.25 s)"),
        ("#d97706", 'stroke-dasharray="5,3"', "三次安全 (T=2.25 s)"),
        ("#6d28d9", "", "五次安全 (T=2.81 s)"),
    ]):
        yy = 250 + idx * 19
        parts.append(f'  <line x1="622" y1="{yy}" x2="646" y2="{yy}" stroke="{col}" stroke-width="2.5" {dash}/>')
        parts.append(f'  <text x="654" y="{yy+4}" font-size="12" fill="#1e293b">{txt}</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 5. plan_trap_vs_triangle.svg
# ===========================================================================
def fig_trap_vs_triangle() -> str:
    parts, foot = _dual_header(
        "1. 长行程标准梯形 (D = 90° ≥ 30°, T = 2.00 s)",
        "2. 短行程退化：对称 vs 非对称三角形 (D = 20°)",
        "当位移小于门槛 D_thresh 时必须拦截负巡航时间 t_c &lt; 0，自动退化为对称或非对称三角形",
    )

    # Left panel: Standard Trapezoid D=90, vm=60, am=120 -> ta=0.5, tc=1.0, T=2.0
    lx0, ly0, lw, lh = 68.0, 326.0, 356.0, 234.0
    mx_l = lambda t: lx0 + (t / 2.2) * lw
    my_l = lambda v: ly0 - (v / 75.0) * lh

    for vv in [0, 20, 40, 60]:
        yy = my_l(vv)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{vv}</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0]:
        xx = mx_l(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:g}</text>')

    # Shaded area under trapezoid
    poly_pts = f"{mx_l(0):.1f},{my_l(0):.1f} {mx_l(0.5):.1f},{my_l(60):.1f} {mx_l(1.5):.1f},{my_l(60):.1f} {mx_l(2.0):.1f},{my_l(0):.1f}"
    parts.append(f'  <polygon points="{poly_pts}" fill="#eff6ff" stroke="none"/>')
    parts.append(f'  <polyline points="{poly_pts}" fill="none" stroke="#2563eb" stroke-width="2.8"/>')
    parts.append(f'  <line x1="{mx_l(0.5):.1f}" y1="{my_l(0):.1f}" x2="{mx_l(0.5):.1f}" y2="{my_l(60):.1f}" stroke="#93c5fd" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{mx_l(1.5):.1f}" y1="{my_l(0):.1f}" x2="{mx_l(1.5):.1f}" y2="{my_l(60):.1f}" stroke="#93c5fd" stroke-width="1.3" stroke-dasharray="4,3"/>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{lx0+8:.1f}" y="{ly0-lh-10:.1f}" font-size="12" font-weight="600" fill="#334155">速度 v (°/s)</text>')
    parts.append(f'  <text x="{lx0+lw:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">t (s)</text>')

    parts.append(f'  <text x="{mx_l(1.0):.1f}" y="{my_l(64):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">匀速巡航 v_m = 60°/s (t_c = 1.0 s)</text>')
    parts.append(f'  <text x="{mx_l(1.0):.1f}" y="{my_l(30):.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">面积 = D = 90°</text>')
    parts.append(f'  <text x="{mx_l(0.25):.1f}" y="{my_l(12):.1f}" text-anchor="middle" font-size="12" fill="#475569">t_a=0.5</text>')
    parts.append(f'  <text x="{mx_l(1.75):.1f}" y="{my_l(12):.1f}" text-anchor="middle" font-size="12" fill="#475569">t_d=0.5</text>')

    # Right panel: Symmetric (am=120) vs Asymmetric (am=120, dm=80) triangle for D=20
    rx0, ry0, rw, rh = 532.0, 326.0, 348.0, 234.0
    mx_r = lambda t: rx0 + (t / 1.05) * rw
    my_r = lambda v: ry0 - (v / 70.0) * rh

    for vv in [0, 20, 40, 60]:
        yy = my_r(vv)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{vv}</text>')
    for tv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        xx = mx_r(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:g}</text>')

    # v_m=60 dashed line
    parts.append(f'  <line x1="{rx0:.1f}" y1="{my_r(60):.1f}" x2="{rx0+rw:.1f}" y2="{my_r(60):.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{rx0+rw-4:.1f}" y="{my_r(60)-6:.1f}" text-anchor="end" font-size="12" fill="#64748b">未触及 v_m = 60°/s</text>')

    # Sym triangle: vp=48.99, tp=0.4082, T=0.8165
    vp_s, tp_s, T_s = math.sqrt(20 * 120), math.sqrt(20 / 120), 2 * math.sqrt(20 / 120)
    pts_s = f"{mx_r(0):.1f},{my_r(0):.1f} {mx_r(tp_s):.1f},{my_r(vp_s):.1f} {mx_r(T_s):.1f},{my_r(0):.1f}"
    parts.append(f'  <polyline points="{pts_s}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')

    # Asym triangle: am=120, dm=80 -> vp=43.8178, t_acc=0.3651, T=0.9129
    vp_a = math.sqrt(2 * 20 * 120 * 80 / 200)
    ta_a, T_a = vp_a / 120.0, vp_a / 120.0 + vp_a / 80.0
    pts_a = f"{mx_r(0):.1f},{my_r(0):.1f} {mx_r(ta_a):.1f},{my_r(vp_a):.1f} {mx_r(T_a):.1f},{my_r(0):.1f}"
    parts.append(f'  <polyline points="{pts_a}" fill="none" stroke="#d97706" stroke-width="2.6" stroke-dasharray="6,3"/>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{rx0+8:.1f}" y="{ry0-rh-10:.1f}" font-size="12" font-weight="600" fill="#334155">速度 v (°/s)</text>')
    parts.append(f'  <text x="{rx0+rw:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">t (s)</text>')

    parts.append(f'  <circle cx="{mx_r(tp_s):.1f}" cy="{my_r(vp_s):.1f}" r="4.2" fill="#0d9488"/>')
    parts.append(f'  <text x="{mx_r(tp_s)+10:.1f}" y="{my_r(vp_s)-4:.1f}" font-size="12" font-weight="700" fill="#0f766e">对称 49.0°/s (T=0.816 s)</text>')
    parts.append(f'  <circle cx="{mx_r(ta_a):.1f}" cy="{my_r(vp_a):.1f}" r="4.2" fill="#d97706"/>')
    parts.append(f'  <text x="{mx_r(ta_a)+14:.1f}" y="{my_r(vp_a)+22:.1f}" font-size="12" font-weight="700" fill="#b45309">非对称 43.8°/s (T=0.913 s)</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 6. plan_scurve_4branch_regimes.svg
# ===========================================================================
def fig_scurve_4branch_regimes() -> str:
    parts, foot = _single_header(
        "对称 S 曲线四分支加速度退化形态与闭式求解判据 (a_m = 120°/s², j_m = 480°/s³)",
        "四分支互不重叠且无迭代闭式求解：先判 v_m 与 a_m²/j_m，再按两道位移门槛拦截负时长",
    )

    cards = [
        (36, 62, "分支 1：极短行程 (4 段)", "D &lt; 15.0° · t_b = 0, t_c = 0", "未达 a_m 与 v_m；t_j = (D / 2j_m)^(1/3)", "#d97706", "#fef3c7", "4seg"),
        (472, 62, "分支 2：低速限长行程 (5 段)", "v_m &lt; a_m²/j_m · t_b = 0, t_c ≥ 0", "未达 a_m 但触顶 v_m；t_j = √(v_m / j_m)", "#6d28d9", "#f5f3ff", "5seg"),
        (36, 232, "分支 3：中短行程 (6 段)", "15.0° ≤ D &lt; 45.0° · t_b ≥ 0, t_c = 0", "触顶 a_m 但未达 v_m；二次闭式解 t_b", "#2563eb", "#eff6ff", "6seg"),
        (472, 232, "分支 4：标准长行程 (7 段)", "D ≥ 45.0° · t_b &gt; 0, t_c ≥ 0", "同时触顶 a_m 与 v_m；T = D/v_m + v_m/a_m + a_m/j_m", "#0d9488", "#f0fdfa", "7seg"),
    ]

    for x, y, title, cond, desc, col, bg, kind in cards:
        w, h = 412, 152
        parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{bg}" fill-opacity="0.45" stroke="{col}" stroke-width="1.4"/>')
        parts.append(f'  <text x="{x+14}" y="{y+22}" font-size="13" font-weight="700" fill="{col}">{title}</text>')
        parts.append(f'  <text x="{x+14}" y="{y+40}" font-size="12" font-weight="600" fill="#475569">条件：{cond}</text>')

        # Mini acceleration plot area inside card
        ax0, ay_mid, aw, ah = x + 28, y + 88, 356, 28
        parts.append(f'  <line x1="{ax0}" y1="{ay_mid}" x2="{ax0+aw}" y2="{ay_mid}" stroke="#94a3b8" stroke-width="1"/>')
        parts.append(f'  <line x1="{ax0}" y1="{ay_mid-ah}" x2="{ax0+aw}" y2="{ay_mid-ah}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>')
        parts.append(f'  <line x1="{ax0}" y1="{ay_mid+ah}" x2="{ax0+aw}" y2="{ay_mid+ah}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>')

        if kind == "4seg":
            # Triangular acc, peak = 0.65*ah, no cruise
            pts = [
                (0.05, 0.0), (0.275, 0.68), (0.50, 0.0), (0.725, -0.68), (0.95, 0.0)
            ]
        elif kind == "5seg":
            # Triangular acc, peak = 0.72*ah, WITH cruise
            pts = [
                (0.05, 0.0), (0.18, 0.72), (0.31, 0.0), (0.69, 0.0), (0.82, -0.72), (0.95, 0.0)
            ]
        elif kind == "6seg":
            # Trapezoidal acc reaching 1.0*ah, NO cruise
            pts = [
                (0.05, 0.0), (0.16, 1.0), (0.39, 1.0), (0.50, 0.0), (0.61, -1.0), (0.84, -1.0), (0.95, 0.0)
            ]
        else:
            # Standard 7-seg: trapezoidal acc + cruise
            pts = [
                (0.05, 0.0), (0.14, 1.0), (0.26, 1.0), (0.35, 0.0),
                (0.65, 0.0), (0.74, -1.0), (0.86, -1.0), (0.95, 0.0)
            ]
        pstr = " ".join(f"{ax0 + px * aw:.1f},{ay_mid - py * ah:.1f}" for px, py in pts)
        parts.append(f'  <polyline points="{pstr}" fill="none" stroke="{col}" stroke-width="2.8"/>')
        parts.append(f'  <text x="{x+w/2:.1f}" y="{y+140}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">{desc}</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 7. plan_scurve_7seg_profile.svg
# ===========================================================================
def fig_scurve_7seg_profile() -> str:
    parts, foot = _single_header(
        "七段对称 S 曲线精确速度 v(t) 与加速度 a(t) 波形（D = 90°, T = 2.25 s）",
        "8 个切换节点与正文手算表逐一精确对应；总耗时仅比梯形多一个斜坡时长 t_j = 0.25 s",
    )

    ts = np.linspace(0.0, 2.25, 300)
    vs, accs = _eval_scurve(ts, 480.0, 0.25, 0.25, 0.75)

    x0, w = 114.0, 720.0
    mx = lambda t: x0 + (t / 2.25) * w

    # Top subplot: velocity v in [0, 65], y in [82, 196]
    vy0, vh = 196.0, 114.0
    my_v = lambda v: vy0 - (v / 68.0) * vh

    # Bottom subplot: acceleration a in [-135, 135], y in [226, 344]
    ay_mid, ah = 285.0, 52.0
    my_a = lambda a: ay_mid - (a / 130.0) * ah

    # Vertical dashed segment lines at 8 nodes
    nodes = [0.00, 0.25, 0.50, 0.75, 1.50, 1.75, 2.00, 2.25]
    for tn in nodes:
        xx = mx(tn)
        parts.append(f'  <line x1="{xx:.1f}" y1="74" x2="{xx:.1f}" y2="348" stroke="#e2e8f0" stroke-width="1.2" stroke-dasharray="4,3"/>')
        parts.append(f'  <text x="{xx:.1f}" y="368" text-anchor="middle" font-size="12" fill="#475569">{tn:.2f}</text>')
    parts.append('  <text x="890" y="368" text-anchor="end" font-size="12" font-weight="600" fill="#334155">t (s)</text>')

    # Segment labels at top
    seg_mids = [
        (0.125, "① +j"), (0.375, "② 0"), (0.625, "③ -j"),
        (1.125, "④ 匀速巡航 (v = 60°/s)"),
        (1.625, "⑤ -j"), (1.875, "⑥ 0"), (2.125, "⑦ +j"),
    ]
    for tm, lbl in seg_mids:
        parts.append(f'  <text x="{mx(tm):.1f}" y="68" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">{lbl}</text>')

    # Horizontal axes & ticks
    parts.append(f'  <line x1="{x0:.1f}" y1="{vy0:.1f}" x2="{x0+w+18:.1f}" y2="{vy0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{x0:.1f}" y1="{my_v(60):.1f}" x2="{x0+w:.1f}" y2="{my_v(60):.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{x0-8:.1f}" y="{my_v(60)+4:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#0f766e">60</text>')
    parts.append(f'  <text x="{x0-8:.1f}" y="{vy0+4:.1f}" text-anchor="end" font-size="12" fill="#475569">0</text>')
    parts.append(f'  <text x="28" y="138" font-size="12" font-weight="700" fill="#0f766e">v (°/s)</text>')

    parts.append(f'  <line x1="{x0:.1f}" y1="{ay_mid:.1f}" x2="{x0+w+18:.1f}" y2="{ay_mid:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{x0-8:.1f}" y="{my_a(120)+4:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">+120</text>')
    parts.append(f'  <text x="{x0-8:.1f}" y="{ay_mid+4:.1f}" text-anchor="end" font-size="12" fill="#475569">0</text>')
    parts.append(f'  <text x="{x0-8:.1f}" y="{my_a(-120)+4:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">-120</text>')
    parts.append(f'  <text x="26" y="288" font-size="12" font-weight="700" fill="#2563eb">a (°/s²)</text>')

    # Curves
    parts.append(f'  <polyline points="{_poly(ts, vs, mx, my_v, 0, 68)}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')
    parts.append(f'  <polyline points="{_poly(ts, accs, mx, my_a, -135, 135)}" fill="none" stroke="#2563eb" stroke-width="2.6"/>')

    # Inline annotations in clear whitespace
    parts.append(f'  <text x="{mx(1.125):.1f}" y="142" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">q 在 t = 1.50 s 达 67.5°，t = 2.25 s 精准到 90.0°</text>')
    parts.append(f'  <text x="{mx(1.125):.1f}" y="274" text-anchor="middle" font-size="12.5" font-weight="700" fill="#2563eb">加速度全程斜坡渐变（C¹ 连续，无力矩阶跃）</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 8. plan_multiaxis_sync_bottleneck.svg
# ===========================================================================
def fig_multiaxis_sync_bottleneck() -> str:
    parts, foot = _single_header(
        "六轴共享标量时间律 s(t)：第 6 轴瓶颈同步降速柱状对比",
        "J4 零位移轴必须掩码跳过除法；公共上限 ṡ_max = 2/3 s⁻¹，全轴同步耗时 T = 2.25 s",
    )

    dqs = [60.0, 30.0, -45.0, 0.0, 60.0, 90.0]
    v_sync = [abs(d) * (2.0 / 3.0) for d in dqs]  # [40, 20, 30, 0, 40, 60]

    x0, y0, w, h = 92.0, 318.0, 764.0, 226.0
    my = lambda v: y0 - (v / 72.0) * h

    for vv in [0, 20, 40, 60]:
        yy = my(vv)
        parts.append(f'  <line x1="{x0:.1f}" y1="{yy:.1f}" x2="{x0+w:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{x0-10:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{vv}</text>')

    y60 = my(60.0)
    parts.append(f'  <line x1="{x0:.1f}" y1="{y60:.1f}" x2="{x0+w:.1f}" y2="{y60:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="6,4"/>')
    parts.append(f'  <text x="{x0+12:.1f}" y="{y60-8:.1f}" font-size="12" font-weight="700" fill="#dc2626">各轴统一速度上限 v_m = 60°/s</text>')

    parts.append(f'  <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0+w+10:.1f}" y2="{y0:.1f}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x0:.1f}" y2="{y0-h-14:.1f}" stroke="#334155" stroke-width="1.5" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{x0+8:.1f}" y="{y0-h-12:.1f}" font-size="12" font-weight="600" fill="#334155">同步峰值速度 (°/s)</text>')

    gap = w / 6.0
    bw = 58.0
    for i, (dq, vs) in enumerate(zip(dqs, v_sync)):
        cx = x0 + (i + 0.5) * gap
        bh = (vs / 72.0) * h
        if i == 5:
            col = "#dc2626"
        elif i == 3:
            col = "#94a3b8"
        else:
            col = "#2563eb"

        if bh > 0:
            parts.append(f'  <rect x="{cx-bw/2:.1f}" y="{y0-bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="5" fill="{col}" fill-opacity="0.86"/>')
            lbl = f"{vs:.0f}°/s (瓶颈)" if i == 5 else f"{vs:.0f}°/s"
            parts.append(f'  <text x="{cx:.1f}" y="{y0-bh-8:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{col}">{lbl}</text>')
        else:
            parts.append(f'  <rect x="{cx-bw/2:.1f}" y="{y0-24:.1f}" width="{bw:.1f}" height="24" rx="4" fill="#f1f5f9" stroke="#cbd5e1" stroke-dasharray="3,2"/>')
            parts.append(f'  <text x="{cx:.1f}" y="{y0-8:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#64748b">跳过</text>')

        parts.append(f'  <text x="{cx:.1f}" y="{y0+20:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">J{i+1}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{y0+38:.1f}" text-anchor="middle" font-size="12" fill="#475569">Δq = {dq:+.0f}°</text>')

    # Callout card in clear upper-center area
    parts.append('  <rect x="278" y="138" width="290" height="50" rx="7" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.2"/>')
    parts.append('  <text x="423" y="158" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">瓶颈轴 J6 决定全局进度上限</text>')
    parts.append('  <text x="423" y="178" text-anchor="middle" font-size="12" fill="#4c1d95">ṡ_max = 60/90 = 2/3 s⁻¹，其余轴等比降速</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 9. plan_dynamics_time_scaling.svg
# ===========================================================================
def fig_dynamics_time_scaling() -> str:
    parts, foot = _dual_header(
        "1. 可行工况：|g| = 35 &lt; τ_max = 50（放慢 α = √2 达标）",
        "2. 不可行反例：|g| = 55 &gt; τ_max = 50（时间缩放无效）",
        "动力学缩放使惯性/科氏力矩按 1/α² 下降，但静态重力矩 g(q) 零缩放；静超限时只能改几何路径",
    )

    # Left panel: stacked bars for alpha=1.0 (35+30=65) vs alpha=sqrt(2) (35+15=50) vs alpha=2.0 (35+7.5=42.5)
    lx0, ly0, lw, lh = 68.0, 326.0, 354.0, 232.0
    my_l = lambda tq: ly0 - (tq / 75.0) * lh

    for tv in [0, 25, 50, 70]:
        yy = my_l(tv)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{tv}</text>')

    y50 = my_l(50.0)
    parts.append(f'  <line x1="{lx0:.1f}" y1="{y50:.1f}" x2="{lx0+lw:.1f}" y2="{y50:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{lx0+lw-4:.1f}" y="{y50-7:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">上限 τ_max = 50 N·m</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{lx0+8:.1f}" y="{ly0-lh-10:.1f}" font-size="12" font-weight="600" fill="#334155">力矩 (N·m)</text>')

    cases_l = [
        ("α = 1.0", 35.0, 30.0, "#dc2626", "65 (超限)"),
        ("α = √2", 35.0, 15.0, "#0d9488", "50 (压线)"),
        ("α = 2.0", 35.0, 7.5, "#2563eb", "42.5 (裕度)"),
    ]
    bw = 66.0
    for idx, (lbl, g_val, d_val, d_col, top_lbl) in enumerate(cases_l):
        cx = lx0 + (idx + 0.5) * (lw / 3.0)
        hg = (g_val / 75.0) * lh
        hd = (d_val / 75.0) * lh
        # Gravity bar (bottom)
        parts.append(f'  <rect x="{cx-bw/2:.1f}" y="{ly0-hg:.1f}" width="{bw:.1f}" height="{hg:.1f}" fill="#64748b" fill-opacity="0.78"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{ly0-hg/2+4:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">g = 35</text>')
        # Dynamic bar (top)
        parts.append(f'  <rect x="{cx-bw/2:.1f}" y="{ly0-hg-hd:.1f}" width="{bw:.1f}" height="{hd:.1f}" fill="{d_col}" fill-opacity="0.85"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{ly0-hg-hd-8:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{d_col}">{top_lbl}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ly0+20:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{lbl}</text>')

    # Right panel: curve of tau(alpha) = 30/alpha^2 + g for g=35 vs g=55
    rx0, ry0, rw, rh = 532.0, 326.0, 348.0, 232.0
    mx_r = lambda a: rx0 + ((a - 1.0) / 3.0) * rw
    my_r = lambda tq: ry0 - (tq / 95.0) * rh

    for tv in [0, 25, 50, 75]:
        yy = my_r(tv)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{tv}</text>')
    for av in [1.0, 1.5, 2.0, 3.0, 4.0]:
        xx = mx_r(av)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{av:g}</text>')

    y50r = my_r(50.0)
    parts.append(f'  <line x1="{rx0:.1f}" y1="{y50r:.1f}" x2="{rx0+rw:.1f}" y2="{y50r:.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{rx0+rw-4:.1f}" y="{y50r+16:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">τ_max = 50 N·m</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{rx0+8:.1f}" y="{ry0-rh-10:.1f}" font-size="12" font-weight="600" fill="#334155">总力矩 τ(α)</text>')
    parts.append(f'  <text x="{rx0+rw:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">放慢倍数 α</text>')

    alphas = np.linspace(1.0, 4.0, 150)
    tau_ok = 35.0 + 30.0 / (alphas**2)
    tau_bad = 55.0 + 30.0 / (alphas**2)
    parts.append(f'  <polyline points="{_poly(alphas, tau_bad, mx_r, my_r, 0, 95)}" fill="none" stroke="#dc2626" stroke-width="2.6"/>')
    parts.append(f'  <polyline points="{_poly(alphas, tau_ok, mx_r, my_r, 0, 95)}" fill="none" stroke="#0d9488" stroke-width="2.6"/>')

    # Asymptote g=55
    parts.append(f'  <line x1="{rx0:.1f}" y1="{my_r(55):.1f}" x2="{rx0+rw:.1f}" y2="{my_r(55):.1f}" stroke="#fca5a5" stroke-width="1.2" stroke-dasharray="3,3"/>')
    parts.append(f'  <text x="{mx_r(2.75):.1f}" y="{my_r(67):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">g = 55 &gt; 50（永不达标）</text>')
    parts.append(f'  <text x="{mx_r(2.85):.1f}" y="{my_r(30):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">g = 35（α ≥ √2 合规）</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 10. plan_slerp_vs_euler.svg
# ===========================================================================
def fig_slerp_vs_euler() -> str:
    parts, foot = _dual_header(
        "1. 四元数双覆盖：最短弧翻转 (dot &lt; 0 取反)",
        "2. 归一化角速度 ||ω(s)|| / ||φ|| 对比",
        "SLERP 与 SO(3) 指数测地线完全等价且角速度恒定 1.000；ZYX 欧拉角插值角速度波动且转轴漂移",
    )

    # Left panel: S^3 great circle schematic showing q0, qf, -qf
    cx, cy, rad = 232.0, 214.0, 108.0
    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.8"/>')

    # Angles on circle: q0 at 20 deg, qf at 75 deg (short arc 55 deg), -qf at 255 deg (long arc)
    a0, af, amf = math.radians(15), math.radians(78), math.radians(258)
    p0 = (cx + rad * math.cos(a0), cy - rad * math.sin(a0))
    pf = (cx + rad * math.cos(af), cy - rad * math.sin(af))
    pmf = (cx + rad * math.cos(amf), cy - rad * math.sin(amf))

    # Short arc (teal) from a0 to af
    th_s = np.linspace(a0, af, 40)
    pts_s = " ".join(f"{cx + rad * math.cos(t):.1f},{cy - rad * math.sin(t):.1f}" for t in th_s)
    parts.append(f'  <polyline points="{pts_s}" fill="none" stroke="#0d9488" stroke-width="4.2"/>')

    # Long arc (red dashed) from a0 to amf going counterclockwise
    th_l = np.linspace(a0, amf, 90)
    pts_l = " ".join(f"{cx + rad * math.cos(t):.1f},{cy - rad * math.sin(t):.1f}" for t in th_l)
    parts.append(f'  <polyline points="{pts_l}" fill="none" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="6,4"/>')

    # Diameter line qf <-> -qf
    parts.append(f'  <line x1="{pf[0]:.1f}" y1="{pf[1]:.1f}" x2="{pmf[0]:.1f}" y2="{pmf[1]:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,3"/>')

    # Points
    parts.append(f'  <circle cx="{p0[0]:.1f}" cy="{p0[1]:.1f}" r="5.5" fill="#0f172a"/>')
    parts.append(f'  <text x="{p0[0]+14:.1f}" y="{p0[1]+4:.1f}" font-size="12.5" font-weight="700" fill="#0f172a">q₀</text>')

    parts.append(f'  <circle cx="{pf[0]:.1f}" cy="{pf[1]:.1f}" r="5.5" fill="#0d9488"/>')
    parts.append(f'  <text x="{pf[0]+12:.1f}" y="{pf[1]-10:.1f}" font-size="12.5" font-weight="700" fill="#0f766e">+q_f (最短弧)</text>')

    parts.append(f'  <circle cx="{pmf[0]:.1f}" cy="{pmf[1]:.1f}" r="5.5" fill="#dc2626"/>')
    parts.append(f'  <text x="{pmf[0]-12:.1f}" y="{pmf[1]+18:.1f}" text-anchor="end" font-size="12.5" font-weight="700" fill="#dc2626">-q_f (同姿态远弧)</text>')

    parts.append('  <text x="112" y="136" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">未翻转绕远弧</text>')
    parts.append('  <text x="348" y="136" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">θ ∈ [0, π/2]</text>')

    parts.append('  <rect x="44" y="346" width="376" height="36" rx="6" fill="#f0fdfa" stroke="#0d9488" stroke-width="1"/>')
    parts.append('  <text x="232" y="369" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">点积 dot &lt; 0 时强制 q_f ← -q_f；dot &gt; 0.999995 切 NLERP</text>')

    # Right panel: Exact normalized angular velocity ||w(s)|| / ||phi||
    # Use the exact rotations from the doc: Exp([0.2,-0.3,0.4]) -> Exp([-0.9,1.1,0.7])
    R0 = Rotation.from_rotvec([0.2, -0.3, 0.4])
    Rf = Rotation.from_rotvec([-0.9, 1.1, 0.7])
    phi_rel = (R0.inv() * Rf).as_rotvec()
    phi_norm = float(np.linalg.norm(phi_rel))

    e0 = R0.as_euler("ZYX")
    ef = Rf.as_euler("ZYX")
    ss = np.linspace(0.0, 1.0, 201)
    ds = ss[1] - ss[0]
    w_euler = np.zeros_like(ss)
    rots_e = [Rotation.from_euler("ZYX", (1.0 - s) * e0 + s * ef) for s in ss]
    for i in range(len(ss)):
        i0 = max(0, i - 1)
        i1 = min(len(ss) - 1, i + 1)
        d_rot = rots_e[i0].inv() * rots_e[i1]
        w_euler[i] = float(np.linalg.norm(d_rot.as_rotvec())) / ((i1 - i0) * ds * phi_norm)
    w_slerp = np.ones_like(ss)

    rx0, ry0, rw, rh = 536.0, 326.0, 344.0, 232.0
    mx_r = lambda s: rx0 + s * rw
    my_r = lambda w: ry0 - (w - 0.96) / (1.14 - 0.96) * rh

    for wv in [0.98, 1.00, 1.04, 1.08, 1.12]:
        yy = my_r(wv)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{wv:.2f}</text>')
    for sv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = mx_r(sv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{sv:g}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{rx0+8:.1f}" y="{ry0-rh-10:.1f}" font-size="12" font-weight="600" fill="#334155">||ω(s)|| / ||φ||</text>')
    parts.append(f'  <text x="{rx0+rw:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">归一化进度 s</text>')

    parts.append(f'  <polyline points="{_poly(ss, w_euler, mx_r, my_r, 0.96, 1.14)}" fill="none" stroke="#d97706" stroke-width="2.6" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_poly(ss, w_slerp, mx_r, my_r, 0.96, 1.14)}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')

    peak_idx = int(np.argmax(w_euler))
    parts.append(f'  <circle cx="{mx_r(ss[peak_idx]):.1f}" cy="{my_r(w_euler[peak_idx]):.1f}" r="4.2" fill="#d97706"/>')
    parts.append(f'  <text x="{mx_r(0.5):.1f}" y="{my_r(1.118):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">ZYX 欧拉角波动 ({w_euler.min():.3f} ~ {w_euler.max():.3f})</text>')
    parts.append(f'  <text x="{mx_r(0.5):.1f}" y="{my_r(0.982):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">SLERP / SO(3) 测地线恒定 1.000</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 11. plan_cspace_full_link_collision.svg
# ===========================================================================
def fig_cspace_full_link_collision() -> str:
    parts, foot = _dual_header(
        "1. 2R 机械臂全连杆穿柱反例 (仅查 TCP 漏检)",
        "2. 离散边加密步距与二分递归防穿墙判据",
        "避障必须检查全连杆包络体而非仅末端 TCP；边校验步距需满足 L_max·Δq_chk ≤ r_min / 2",
    )

    # Left panel: 2R arm l1=0.5, l2=0.4 at q=[0, pi/2] -> base(0,0), elbow(0.5,0), tcp(0.5,0.4)
    # Obstacle at (0.25, 0) with r=0.08
    ox, oy, scale = 80.0, 290.0, 440.0
    mx = lambda x: ox + x * scale
    my = lambda y: oy - y * scale

    parts.append(f'  <line x1="{ox-24:.1f}" y1="{oy:.1f}" x2="{mx(0.68):.1f}" y2="{oy:.1f}" stroke="#94a3b8" stroke-width="1.2" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{ox:.1f}" y1="{oy+24:.1f}" x2="{ox:.1f}" y2="{my(0.52):.1f}" stroke="#94a3b8" stroke-width="1.2" marker-end="url(#arr-dark)"/>')

    # Obstacle pillar at (0.25, 0), r=0.08
    parts.append(f'  <circle cx="{mx(0.25):.1f}" cy="{my(0.0):.1f}" r="{0.08*scale:.1f}" fill="#fee2e2" stroke="#dc2626" stroke-width="2.2"/>')
    # Link 1 & Link 2
    parts.append(f'  <line x1="{mx(0):.1f}" y1="{my(0):.1f}" x2="{mx(0.5):.1f}" y2="{my(0):.1f}" stroke="#dc2626" stroke-width="7" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{mx(0.5):.1f}" y1="{my(0):.1f}" x2="{mx(0.5):.1f}" y2="{my(0.4):.1f}" stroke="#2563eb" stroke-width="7" stroke-linecap="round"/>')

    # Distance line from obstacle center to TCP
    parts.append(f'  <line x1="{mx(0.25):.1f}" y1="{my(0):.1f}" x2="{mx(0.5):.1f}" y2="{my(0.4):.1f}" stroke="#0d9488" stroke-width="1.6" stroke-dasharray="5,4"/>')

    # Joints
    parts.append(f'  <circle cx="{mx(0):.1f}" cy="{my(0):.1f}" r="6" fill="#0f172a"/>')
    parts.append(f'  <circle cx="{mx(0.5):.1f}" cy="{my(0):.1f}" r="5.5" fill="#0f172a"/>')
    parts.append(f'  <circle cx="{mx(0.5):.1f}" cy="{my(0.4):.1f}" r="6" fill="#0d9488"/>')

    parts.append(f'  <text x="{mx(0):.1f}" y="{oy+36:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">基座 (0,0)</text>')
    parts.append(f'  <text x="{mx(0.25):.1f}" y="{oy+52:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">立柱 (0.25, 0) 被连杆1穿心</text>')
    parts.append(f'  <text x="{mx(0.5):.1f}" y="{oy+24:.1f}" text-anchor="middle" font-size="12" fill="#334155">肘部 (0.5, 0)</text>')
    parts.append(f'  <text x="{mx(0.5):.1f}" y="{my(0.4)-14:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">TCP (0.5, 0.4)</text>')
    parts.append(f'  <text x="{mx(0.26):.1f}" y="{my(0.26):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">距柱 0.472 m</text>')
    parts.append(f'  <text x="{mx(0.26):.1f}" y="{my(0.26)+18:.1f}" text-anchor="middle" font-size="12" fill="#0f766e">(看似安全)</text>')

    # Right panel: Edge discretization & binary subdivision
    # Top sub-row: coarse step misses thin wall
    parts.append('  <text x="688" y="84" text-anchor="middle" font-size="12.5" font-weight="700" fill="#dc2626">粗步长校验：两端无碰但直接跨墙漏检</text>')
    parts.append('  <rect x="676" y="102" width="24" height="66" rx="3" fill="#fee2e2" stroke="#dc2626" stroke-width="1.8"/>')
    parts.append('  <line x1="524" y1="135" x2="852" y2="135" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="6,4"/>')
    parts.append('  <circle cx="524" cy="135" r="5.5" fill="#0d9488"/>')
    parts.append('  <circle cx="852" cy="135" r="5.5" fill="#0d9488"/>')
    parts.append('  <text x="524" y="160" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">q_near</text>')
    parts.append('  <text x="852" y="160" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">q_new</text>')
    parts.append('  <text x="768" y="124" text-anchor="middle" font-size="12" font-weight="600" fill="#dc2626">薄障碍穿墙</text>')

    # Bottom sub-row: binary subdivision hits obstacle immediately at s=0.5
    parts.append('  <text x="688" y="210" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">加密步距 + 二分递归：先查中点 s=0.5 立即拦截</text>')
    parts.append('  <rect x="676" y="228" width="24" height="66" rx="3" fill="#fee2e2" stroke="#dc2626" stroke-width="1.8"/>')
    parts.append('  <line x1="524" y1="261" x2="852" y2="261" stroke="#0d9488" stroke-width="2.4"/>')
    for frac, col in [(0.0, "#0d9488"), (0.25, "#2563eb"), (0.5, "#dc2626"), (0.75, "#2563eb"), (1.0, "#0d9488")]:
        xx = 524 + frac * (852 - 524)
        parts.append(f'  <circle cx="{xx:.1f}" cy="261" r="5.2" fill="{col}"/>')
    parts.append('  <text x="688" y="314" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">s = 0.5 命中即中止</text>')

    parts.append('  <rect x="498" y="334" width="380" height="46" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1"/>')
    parts.append('  <text x="688" y="353" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">N_chk = ⌈2·L_max·‖Δq‖ / r_min⌉</text>')
    parts.append('  <text x="688" y="372" text-anchor="middle" font-size="12" fill="#4c1d95">算例：L_max = 0.9, r_min = 0.08, ‖Δq‖ = 0.5 ⇒ N_chk = 12</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 12. plan_rrt_star_rewire.svg
# ===========================================================================
def fig_rrt_star_rewire() -> str:
    parts, foot = _dual_header(
        "1. RRT* 四节点 Rewire 重连降本 (5.00 → 4.236)",
        "2. Informed RRT* 焦点椭球剪枝 (c_min=8, c_best=9)",
        "RRT* 局部换父重连实现渐近最优；拿到首解后 Informed RRT* 将采样锁在椭球内大幅提速",
    )

    # Left panel: exact 4-node geometry (0,0), (0,3), (2,3), (2,1)
    ox, oy, sc = 110.0, 326.0, 74.0
    mx = lambda x: ox + x * sc
    my = lambda y: oy - y * sc

    # Grid
    for gx in [0, 1, 2, 3]:
        parts.append(f'  <line x1="{mx(gx):.1f}" y1="{oy:.1f}" x2="{mx(gx):.1f}" y2="{my(3.2):.1f}" stroke="#f1f5f9" stroke-width="1"/>')
    for gy in [0, 1, 2, 3]:
        parts.append(f'  <line x1="{ox:.1f}" y1="{my(gy):.1f}" x2="{mx(3.2):.1f}" y2="{my(gy):.1f}" stroke="#f1f5f9" stroke-width="1"/>')

    # Old edges: root(0,0)->detour(0,3) and detour(0,3)->child(2,3) [cut]
    parts.append(f'  <line x1="{mx(0):.1f}" y1="{my(0):.1f}" x2="{mx(0):.1f}" y2="{my(3):.1f}" stroke="#94a3b8" stroke-width="2.4"/>')
    parts.append(f'  <line x1="{mx(0):.1f}" y1="{my(3):.1f}" x2="{mx(2):.1f}" y2="{my(3):.1f}" stroke="#dc2626" stroke-width="2.4" stroke-dasharray="6,4"/>')
    # Cross mark on cut edge
    parts.append(f'  <text x="{mx(1.15):.1f}" y="{my(3)+20:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">剪断旧边 (原总长 5.00)</text>')

    # New edges: root(0,0)->new(2,1) and new(2,1)->child(2,3)
    parts.append(f'  <line x1="{mx(0):.1f}" y1="{my(0):.1f}" x2="{mx(2):.1f}" y2="{my(1):.1f}" stroke="#0d9488" stroke-width="3.0" marker-end="url(#arr-teal)"/>')
    parts.append(f'  <line x1="{mx(2):.1f}" y1="{my(1):.1f}" x2="{mx(2):.1f}" y2="{my(3):.1f}" stroke="#6d28d9" stroke-width="3.0" marker-end="url(#arr-purple)"/>')

    # Nodes
    nodes = [
        (0, 0, "#0f172a", "q_root (0,0)", 0, 22),
        (0, 3, "#64748b", "q_detour (0,3)", 0, -14),
        (2, 3, "#6d28d9", "q_child (2,3)", 64, 4),
        (2, 1, "#0d9488", "q_new (2,1)", 64, 4),
    ]
    for nx, ny, col, lbl, dx, dy in nodes:
        parts.append(f'  <circle cx="{mx(nx):.1f}" cy="{my(ny):.1f}" r="5.5" fill="{col}"/>')
        parts.append(f'  <text x="{mx(nx)+dx:.1f}" y="{my(ny)+dy:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{col}">{lbl}</text>')

    parts.append(f'  <text x="{mx(1.1):.1f}" y="{my(0.35):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">√5 ≈ 2.236</text>')
    parts.append(f'  <text x="{mx(2.0)+56:.1f}" y="{my(2.0):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#6d28d9">新边 +2.00</text>')
    parts.append('  <rect x="44" y="354" width="376" height="28" rx="6" fill="#f0fdfa" stroke="#0d9488" stroke-width="1"/>')
    parts.append('  <text x="232" y="373" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">单次 Rewire 总代价：5.00 → 4.236（降本 15.3%）</text>')

    # Right panel: Informed RRT* ellipsoid (c_min=8, c_best=9 -> a=4.5, b=sqrt(17)/2=2.0615)
    ecx, ecy = 688.0, 214.0
    rx_e, ry_e = 152.0, 70.0  # proportional to 4.5 : 2.0615
    c_pix = rx_e * (4.0 / 4.5)  # foci at +/- c

    # Outer workspace box (wasted sampling area)
    parts.append('  <rect x="502" y="78" width="372" height="252" rx="6" fill="#f8fafc" stroke="#cbd5e1" stroke-dasharray="4,3"/>')
    parts.append('  <text x="514" y="98" font-size="12" fill="#64748b">全空间均匀采样区（高维 99%+ 无效）</text>')

    # Informed ellipsoid
    parts.append(f'  <ellipse cx="{ecx:.1f}" cy="{ecy:.1f}" rx="{rx_e:.1f}" ry="{ry_e:.1f}" fill="#f5f3ff" stroke="#6d28d9" stroke-width="2.5"/>')

    # Foci q_start, q_goal
    fx1, fx2 = ecx - c_pix, ecx + c_pix
    parts.append(f'  <line x1="{fx1:.1f}" y1="{ecy:.1f}" x2="{fx2:.1f}" y2="{ecy:.1f}" stroke="#94a3b8" stroke-width="1.3" stroke-dasharray="4,3"/>')
    parts.append(f'  <circle cx="{fx1:.1f}" cy="{ecy:.1f}" r="5.5" fill="#0d9488"/>')
    parts.append(f'  <circle cx="{fx2:.1f}" cy="{ecy:.1f}" r="5.5" fill="#2563eb"/>')
    parts.append(f'  <text x="{fx1:.1f}" y="{ecy+22:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">q_start</text>')
    parts.append(f'  <text x="{fx2:.1f}" y="{ecy+22:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">q_goal</text>')

    # Minor axis annotation
    parts.append(f'  <line x1="{ecx:.1f}" y1="{ecy-ry_e:.1f}" x2="{ecx:.1f}" y2="{ecy+ry_e:.1f}" stroke="#6d28d9" stroke-width="1.4" stroke-dasharray="3,3"/>')
    parts.append(f'  <text x="{ecx:.1f}" y="{ecy-ry_e-10:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#6d28d9">短轴直径 √(c_best² - c_min²) = 4.123</text>')
    parts.append(f'  <text x="{ecx:.1f}" y="{ecy-10:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#4c1d95">焦距 c_min = 8.0</text>')

    parts.append('  <rect x="502" y="344" width="372" height="38" rx="6" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1"/>')
    parts.append('  <text x="688" y="368" text-anchor="middle" font-size="12" font-weight="600" fill="#4c1d95">仅在 ‖q-q_start‖ + ‖q_goal-q‖ ≤ c_best 内采样</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 13. plan_stanley_front_axle_geometry.svg
# ===========================================================================
def fig_stanley_front_axle_geometry() -> str:
    parts, foot = _dual_header(
        "1. 前轴参考几何、航向误差与横向投影",
        "2. CT_SIGN 符号铁律（防正反馈发散）",
        "Stanley 锚定前轴 (x_f, y_f) 消除入弯相位滞后；左转为正时左偏必须右打舵 (CT_SIGN = -1)",
    )

    # Left panel: Reference path (horizontal line) + tilted vehicle body
    # Reference path at y=282
    py = 282.0
    parts.append(f'  <line x1="48" y1="{py:.1f}" x2="416" y2="{py:.1f}" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arr-teal)"/>')
    parts.append(f'  <text x="366" y="{py+20:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">参考路径 ψ_path</text>')

    # Rear axle (130, 178) -> Front axle (278, 134), yaw ~ 16.5 deg (tilted upward-right)
    rx, ry = 128.0, 186.0
    fx, fy = 268.0, 146.0
    parts.append(f'  <line x1="{rx:.1f}" y1="{ry:.1f}" x2="{fx:.1f}" y2="{fy:.1f}" stroke="#0f172a" stroke-width="4.5" stroke-linecap="round"/>')
    parts.append(f'  <circle cx="{rx:.1f}" cy="{ry:.1f}" r="5.5" fill="#64748b"/>')
    parts.append(f'  <circle cx="{fx:.1f}" cy="{fy:.1f}" r="6" fill="#2563eb"/>')

    # Heading line extended from front axle
    parts.append(f'  <line x1="{fx:.1f}" y1="{fy:.1f}" x2="366" y2="118" stroke="#64748b" stroke-width="1.5" stroke-dasharray="5,4"/>')
    # Steered front wheel direction (turning right toward path, delta < 0)
    parts.append(f'  <line x1="{fx:.1f}" y1="{fy:.1f}" x2="364" y2="188" stroke="#dc2626" stroke-width="2.8" marker-end="url(#arr-red)"/>')

    # Perpendicular projection from front axle to path
    parts.append(f'  <line x1="{fx:.1f}" y1="{py:.1f}" x2="{fx:.1f}" y2="{fy+8:.1f}" stroke="#6d28d9" stroke-width="2.0" marker-end="url(#arr-purple)"/>')
    parts.append(f'  <circle cx="{fx:.1f}" cy="{py:.1f}" r="4.5" fill="#0d9488"/>')

    # Labels
    parts.append(f'  <text x="{rx:.1f}" y="{ry+24:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#475569">后轴 (x, y)</text>')
    parts.append(f'  <text x="196" y="146" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">轴距 L</text>')
    parts.append(f'  <text x="{fx:.1f}" y="{fy-16:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">前轴 (x_f, y_f)</text>')
    parts.append(f'  <text x="380" y="198" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">前轮方向 δ</text>')
    parts.append(f'  <text x="318" y="222" text-anchor="middle" font-size="12" font-weight="700" fill="#6d28d9">e_left &gt; 0</text>')
    parts.append(f'  <text x="{fx:.1f}" y="{py+20:.1f}" text-anchor="middle" font-size="12" fill="#0f766e">(x₀, y₀)</text>')

    parts.append('  <rect x="44" y="336" width="376" height="44" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1"/>')
    parts.append('  <text x="232" y="355" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">δ = ψ_e + arctan(K·e / v)</text>')
    parts.append('  <text x="232" y="373" text-anchor="middle" font-size="12" fill="#1e40af">e_left = -(x_f-x₀)sinψ + (y_f-y₀)cosψ</text>')

    # Right panel: Sign convention comparison cards
    parts.append('  <rect x="498" y="72" width="380" height="128" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>')
    parts.append('  <text x="688" y="96" text-anchor="middle" font-size="13" font-weight="700" fill="#0f766e">正确约定：CT_SIGN = -1.0（负反馈收敛）</text>')
    parts.append('  <text x="516" y="122" font-size="12" fill="#1e293b">1. 车辆位于路径左侧：e_left &gt; 0</text>')
    parts.append('  <text x="516" y="146" font-size="12" fill="#1e293b">2. 转换右偏为正：e = -e_left &lt; 0</text>')
    parts.append('  <text x="516" y="170" font-size="12" font-weight="700" fill="#0f766e">3. 右手系左转为正 ⇒ 输出 δ &lt; 0（右打舵回中线）</text>')

    parts.append('  <rect x="498" y="218" width="380" height="106" rx="8" fill="#fef2f2" stroke="#dc2626" stroke-width="1.5"/>')
    parts.append('  <text x="688" y="242" text-anchor="middle" font-size="13" font-weight="700" fill="#dc2626">符号接反：直接代入 e_left（正反馈发散）</text>')
    parts.append('  <text x="516" y="268" font-size="12" fill="#1e293b">车辆在左侧 (e_left &gt; 0) 反而输出 δ &gt; 0（继续左转）</text>')
    parts.append('  <text x="516" y="294" font-size="12" font-weight="700" fill="#dc2626">实车首测：手推偏离 20 cm，若越跑越偏立刻翻转符号</text>')

    parts.append('  <rect x="498" y="340" width="380" height="40" rx="6" fill="#fef3c7" stroke="#d97706" stroke-width="1"/>')
    parts.append('  <text x="688" y="365" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">航向差必须 wrap 到 (-π, π]，严防跨 ±π 猛打一圈</text>')

    parts.append(foot)
    return "\n".join(parts)


# ===========================================================================
# 14. plan_stanley_convergence_and_ff.svg
# ===========================================================================
def fig_stanley_convergence_and_ff() -> str:
    parts, foot = _dual_header(
        "1. 闭环横向误差收敛轨迹 (e₀ = 0.30 m, K = 1.5)",
        "2. 低速软化抑振与弯道曲率前馈效果对比",
        "增广 Stanley = 航向误差 + 软化横向反馈 + 曲率前馈 atan(Lκ)，兼顾零速平稳与零稳态外偏",
    )

    # Simulate exact Stanley ODE: e_dot = -v * sin(atan(K*e / (ks + v)))
    def sim(v: float, ks: float, T: float = 3.0, dt: float = 0.01):
        ts = np.arange(0.0, T + 1e-9, dt)
        es = np.zeros_like(ts)
        e = 0.30
        for i in range(len(ts)):
            es[i] = e
            de = -v * math.sin(math.atan2(1.5 * e, ks + v))
            e += de * dt
        return ts, es

    ts, e_fast = sim(2.0, 0.0)
    _, e_soft = sim(2.0, 0.5)
    _, e_slow = sim(0.4, 0.0)

    # Left panel
    lx0, ly0, lw, lh = 68.0, 326.0, 356.0, 232.0
    mx_l = lambda t: lx0 + (t / 3.0) * lw
    my_l = lambda e: ly0 - (e / 0.34) * lh

    for ev in [0.0, 0.1, 0.2, 0.3]:
        yy = my_l(ev)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-8:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{ev:.1f}</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        xx = mx_l(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#f1f5f9" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:g}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-12:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{lx0+8:.1f}" y="{ly0-lh-10:.1f}" font-size="12" font-weight="600" fill="#334155">横向误差 e (m)</text>')
    parts.append(f'  <text x="{lx0+lw:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#475569">时间 t (s)</text>')

    parts.append(f'  <polyline points="{_poly(ts, e_fast, mx_l, my_l, 0, 0.34)}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')
    parts.append(f'  <polyline points="{_poly(ts, e_soft, mx_l, my_l, 0, 0.34)}" fill="none" stroke="#2563eb" stroke-width="2.5" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_poly(ts, e_slow, mx_l, my_l, 0, 0.34)}" fill="none" stroke="#d97706" stroke-width="2.4" stroke-dasharray="3,2"/>')

    # Legend left top-right
    parts.append('  <rect x="206" y="76" width="210" height="72" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#cbd5e1"/>')
    for idx, (col, dash, txt) in enumerate([
        ("#0d9488", "", "v=2.0, k_s=0 (τ=0.67 s)"),
        ("#2563eb", 'stroke-dasharray="5,3"', "v=2.0, k_s=0.5 (τ=0.83 s)"),
        ("#d97706", 'stroke-dasharray="3,2"', "v=0.4, k_s=0 (大转角切入)"),
    ]):
        yy = 94 + idx * 20
        parts.append(f'  <line x1="216" y1="{yy}" x2="240" y2="{yy}" stroke="{col}" stroke-width="2.5" {dash}/>')
        parts.append(f'  <text x="246" y="{yy+4}" font-size="12" fill="#1e293b">{txt}</text>')

    # Right panel: Two comparison bar blocks (Low-speed steering suppression & Cornering steady-state error)
    # Top block: Low speed v=0.05, e=0.30 -> ks=0 gives 83.7 deg, ks=0.5 gives 39.3 deg
    parts.append('  <rect x="498" y="68" width="380" height="146" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="688" y="92" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">极低速首拍舵角抑制 (v = 0.05 m/s, e = 0.30 m)</text>')

    # Bar 1: ks=0 -> 83.7 deg
    parts.append('  <text x="514" y="130" font-size="12" font-weight="600" fill="#dc2626">无软化 k_s = 0</text>')
    parts.append('  <rect x="616" y="114" width="184" height="22" rx="4" fill="#dc2626" fill-opacity="0.85"/>')
    parts.append('  <text x="808" y="130" font-size="12" font-weight="700" fill="#dc2626">83.7°</text>')

    # Bar 2: ks=0.5 -> 39.3 deg
    parts.append('  <text x="514" y="168" font-size="12" font-weight="600" fill="#0f766e">加软化 k_s = 0.5</text>')
    parts.append('  <rect x="616" y="152" width="86" height="22" rx="4" fill="#0d9488" fill-opacity="0.88"/>')
    parts.append('  <text x="710" y="168" font-size="12" font-weight="700" fill="#0f766e">39.3° (大幅平抑)</text>')
    parts.append('  <text x="688" y="200" text-anchor="middle" font-size="12" fill="#475569">消除起步与停车时的分母除零抽搐</text>')

    # Bottom block: Cornering R=2.0m (kappa=0.5), v=2.0 -> no FF e_ss=13.7 cm, with FF=0 cm
    parts.append('  <rect x="498" y="232" width="380" height="146" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="688" y="256" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">定曲率弯道稳态外偏 (R = 2.0 m, v = 2.0 m/s)</text>')

    parts.append('  <text x="514" y="294" font-size="12" font-weight="600" fill="#d97706">无前馈 (纯反馈)</text>')
    parts.append('  <rect x="626" y="278" width="146" height="22" rx="4" fill="#d97706" fill-opacity="0.85"/>')
    parts.append('  <text x="780" y="294" font-size="12" font-weight="700" fill="#b45309">13.67 cm</text>')

    parts.append('  <text x="514" y="332" font-size="12" font-weight="600" fill="#2563eb">加曲率前馈</text>')
    parts.append('  <rect x="626" y="316" width="8" height="22" rx="3" fill="#2563eb"/>')
    parts.append('  <text x="644" y="332" font-size="12" font-weight="700" fill="#1e40af">0 cm（δ_ff = 5.85° 预先抵消）</text>')
    parts.append('  <text x="688" y="364" text-anchor="middle" font-size="12" fill="#475569">曲率 κ 必须平滑滤波，严禁原始三点噪点差分</text>')

    parts.append(foot)
    return "\n".join(parts)


GENERATORS = {
    "plan_move_jlc_geometry.svg": fig_move_jlc_geometry,
    "plan_spline_vs_runge.svg": fig_spline_vs_runge,
    "plan_cubic_vs_quintic_acc.svg": fig_cubic_vs_quintic_acc,
    "plan_poly_t2_vs_tmin.svg": fig_poly_t2_vs_tmin,
    "plan_trap_vs_triangle.svg": fig_trap_vs_triangle,
    "plan_scurve_4branch_regimes.svg": fig_scurve_4branch_regimes,
    "plan_scurve_7seg_profile.svg": fig_scurve_7seg_profile,
    "plan_multiaxis_sync_bottleneck.svg": fig_multiaxis_sync_bottleneck,
    "plan_dynamics_time_scaling.svg": fig_dynamics_time_scaling,
    "plan_slerp_vs_euler.svg": fig_slerp_vs_euler,
    "plan_cspace_full_link_collision.svg": fig_cspace_full_link_collision,
    "plan_rrt_star_rewire.svg": fig_rrt_star_rewire,
    "plan_stanley_front_axle_geometry.svg": fig_stanley_front_axle_geometry,
    "plan_stanley_convergence_and_ff.svg": fig_stanley_convergence_and_ff,
}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in GENERATORS.items():
        svg_text = fn()
        out_path = FIG_DIR / name
        out_path.write_text(svg_text, encoding="utf-8")
        print(f"Generated {out_path.name} ({len(svg_text)} bytes)")


if __name__ == "__main__":
    main()
