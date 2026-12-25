"""生成第六批运动规划与轨迹生成矢量图（共 6 张双联图）。

输出目录: docs/assets/figures/
1. poly_vs_scurve_profiles.svg       — 多项式/梯形/S曲线速度与加速度冲击对比
2. multi_axis_sync_and_slerp.svg      — 六轴等比时间同步与 SO(3)/SLERP vs 欧拉插值角速度对比
3. cspace_rrt_and_rewire.svg          — RRT 构型空间避障树扩展与 RRT* ChooseParent/Rewire 降本几何
4. trot_phase_and_swing_traj.svg      — 对角 Trot 重叠支撑相序与摆动足端位置/速度/加速度剖面
5. raibert_yaw_and_terrain_adapt.svg  — 俯视几何转向足端修正分布与泄漏积分慢时标地形响应
6. stanley_geometry_and_convergence.svg — Stanley 前轴有符号几何关系与多速度闭环收敛曲线
"""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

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
        ("arrow-green", "#16a34a"),
    ]
    out = ["  <defs>"]
    for mid, color in markers:
        out.append(
            f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6.0" markerHeight="6.0" orient="auto-start-reverse">'
            f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{color}"/></marker>'
        )
    out.append("  </defs>")
    return "\n".join(out)


def _svg_header(width: int = 920, height: int = 440) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        f'  <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="12" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
    ]


def _polyline(xs: np.ndarray, ys: np.ndarray, map_x, map_y, y_min: float, y_max: float) -> str:
    pts = []
    for xv, yv in zip(xs, ys):
        yv_c = float(np.clip(yv, y_min - 0.04 * (y_max - y_min), y_max + 0.04 * (y_max - y_min)))
        pts.append(f"{map_x(float(xv)):.1f},{map_y(yv_c):.1f}")
    return " ".join(pts)


def _eval_scurve_vec(ts: np.ndarray, jm: float = 480.0, tj: float = 0.25, tb: float = 0.25, tc: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    durations = [tj, tb, tj, tc, tj, tb, tj]
    jerks = [jm, 0.0, -jm, 0.0, -jm, 0.0, jm]
    vs, accs = np.zeros_like(ts), np.zeros_like(ts)
    for idx, t in enumerate(ts):
        v, a, rem = 0.0, 0.0, float(t)
        for dt_seg, j_seg in zip(durations, jerks):
            if rem <= dt_seg + 1e-12:
                dt = max(0.0, rem)
                vs[idx] = v + a * dt + 0.5 * j_seg * dt**2
                accs[idx] = a + j_seg * dt
                break
            v = v + a * dt_seg + 0.5 * j_seg * dt_seg**2
            a = a + j_seg * dt_seg
            rem -= dt_seg
    return vs, accs


# ---------------------------------------------------------------------------
# 1. poly_vs_scurve_profiles.svg
# ---------------------------------------------------------------------------
def build_poly_vs_scurve_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. D=90° 速度剖面对比 (五次/三次/梯形/7段S曲线)</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. 加速度连续性对比 (端点阶跃 vs 有限 Jerk)</text>')

    D, T_poly = 90.0, 2.0
    ts_poly = np.linspace(0.0, T_poly, 241)
    r = ts_poly / T_poly
    v_cub = (D / T_poly) * (6.0 * r - 6.0 * r**2)
    a_cub = (D / T_poly**2) * (6.0 - 12.0 * r)
    v_qui = (D / T_poly) * (30.0 * r**2 - 60.0 * r**3 + 30.0 * r**4)
    a_qui = (D / T_poly**2) * (60.0 * r - 180.0 * r**2 + 120.0 * r**3)

    # Trapezoidal T=2.0 (ta=0.5, tc=1.0)
    ts_trap = np.array([0.0, 0.5, 1.5, 2.0])
    v_trap = np.array([0.0, 60.0, 60.0, 0.0])
    ts_trap_a = np.array([0.0, 0.001, 0.499, 0.501, 1.499, 1.501, 1.999, 2.0])
    a_trap = np.array([0.0, 120.0, 120.0, 0.0, 0.0, -120.0, -120.0, 0.0])

    # 7-seg S-curve T=2.25
    ts_sc = np.linspace(0.0, 2.25, 271)
    v_sc, a_sc = _eval_scurve_vec(ts_sc)

    # --- Left Panel: Velocity ---
    lx0, ly0, lw, lh = 62.0, 326.0, 350.0, 244.0
    t_max, v_min, v_max = 2.4, 0.0, 95.0
    mx_l = lambda t: lx0 + (t / t_max) * lw
    my_l = lambda v: ly0 - ((v - v_min) / (v_max - v_min)) * lh

    for val in [0, 30, 60, 90]:
        yy = my_l(val)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val}</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.25]:
        xx = mx_l(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:g}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0+lw+4:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">t (s)</text>')
    parts.append(f'  <text x="{lx0+6:.1f}" y="{ly0-lh-8:.1f}" font-size="12" fill="#1e293b">速度 (°/s)</text>')

    # Limit line v_m = 60
    y60 = my_l(60.0)
    parts.append(f'  <line x1="{lx0:.1f}" y1="{y60:.1f}" x2="{lx0+lw:.1f}" y2="{y60:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{lx0+lw-4:.1f}" y="{y60-5:.1f}" text-anchor="end" font-size="12" fill="#475569">限幅 v_m=60°/s</text>')

    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.1" stroke-dasharray="6,3" points="{_polyline(ts_poly, v_qui, mx_l, my_l, v_min, v_max)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#d97706" stroke-width="2.0" stroke-dasharray="3,2" points="{_polyline(ts_poly, v_cub, mx_l, my_l, v_min, v_max)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="{_polyline(ts_trap, v_trap, mx_l, my_l, v_min, v_max)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.5" points="{_polyline(ts_sc, v_sc, mx_l, my_l, v_min, v_max)}"/>')

    # Peak markers
    parts.append(f'  <circle cx="{mx_l(1.0):.1f}" cy="{my_l(84.375):.1f}" r="3.5" fill="#dc2626"/>')
    parts.append(f'  <text x="{mx_l(1.0)+6:.1f}" y="{my_l(84.375)-3:.1f}" font-size="12" font-weight="600" fill="#dc2626">五次 84.4 (超限)</text>')
    parts.append(f'  <circle cx="{mx_l(1.0):.1f}" cy="{my_l(67.5):.1f}" r="3.2" fill="#d97706"/>')
    parts.append(f'  <text x="{mx_l(1.0)+6:.1f}" y="{my_l(67.5)-4:.1f}" font-size="12" fill="#b45309">三次 67.5</text>')

    # Legend left bottom (inside clear empty area beneath plateau)
    parts.append('  <rect x="148" y="232" width="136" height="72" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    for idx, (col, dash, lbl) in enumerate([
        ("#dc2626", 'stroke-dasharray="5,3"', "五次多项式 (T=2.0)"),
        ("#d97706", 'stroke-dasharray="3,2"', "三次多项式 (T=2.0)"),
        ("#2563eb", "", "梯形曲线 (T=2.0)"),
        ("#0d9488", "", "7段S曲线 (T=2.25)"),
    ]):
        yy = 247 + idx * 16
        parts.append(f'  <line x1="156" y1="{yy}" x2="176" y2="{yy}" stroke="{col}" stroke-width="2.2" {dash}/>')
        parts.append(f'  <text x="181" y="{yy+3.5:.1f}" font-size="12" fill="#1e293b">{lbl}</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">多项式指定 T=2s 时速度超限；梯形/S曲线严格贴合 v_m=60°/s 平台</text>')

    # --- Right Panel: Acceleration ---
    rx0, ry0, rw, rh = 524.0, 326.0, 344.0, 244.0
    a_min, a_max = -155.0, 155.0
    mx_r = lambda t: rx0 + (t / t_max) * rw
    my_r = lambda a: ry0 - ((a - a_min) / (a_max - a_min)) * rh

    for val in [-120, -60, 0, 60, 120]:
        yy = my_r(val)
        stroke = "#94a3b8" if val == 0 else "#e2e8f0"
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val}</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.25]:
        xx = mx_r(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:g}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">t (s)</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-8:.1f}" font-size="12" fill="#1e293b">加速度 (°/s²)</text>')

    parts.append(f'  <polyline fill="none" stroke="#d97706" stroke-width="1.9" stroke-dasharray="3,2" points="{_polyline(ts_poly, a_cub, mx_r, my_r, a_min, a_max)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="5,3" points="{_polyline(ts_poly, a_qui, mx_r, my_r, a_min, a_max)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.1" points="{_polyline(ts_trap_a, a_trap, mx_r, my_r, a_min, a_max)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.6" points="{_polyline(ts_sc, a_sc, mx_r, my_r, a_min, a_max)}"/>')

    # Annotations for discontinuities
    parts.append(f'  <circle cx="{mx_r(0.0):.1f}" cy="{my_r(135.0):.1f}" r="3.5" fill="#d97706"/>')
    parts.append(f'  <text x="{mx_r(0.05):.1f}" y="{my_r(148.0):.1f}" font-size="12" font-weight="600" fill="#b45309">三次跳变 ±135</text>')
    parts.append(f'  <text x="{mx_r(0.75):.1f}" y="{my_r(114.0):.1f}" font-size="12" fill="#1d4ed8">梯形跃升 ±120</text>')
    parts.append(f'  <text x="{mx_r(2.08):.1f}" y="{my_r(-62.0):.1f}" font-size="12" font-weight="600" fill="#0f766e">S曲线</text>')
    parts.append(f'  <text x="{mx_r(2.05):.1f}" y="{my_r(-92.0):.1f}" font-size="12" font-weight="600" fill="#0f766e">斜坡渐变</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">三次端加/梯形垂直阶跃激发冲击；S曲线全程 C¹ 连续加速度</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">多项式需校核速度峰值；梯形有加速度阶跃，七段 S 曲线实现全程 C¹ 连续加速度</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. multi_axis_sync_and_slerp.svg
# ---------------------------------------------------------------------------
def build_multi_axis_sync_and_slerp_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. 六轴运输共同时间律 s(t) 等比同步折算</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. 3D 姿态插值角速度对比 (SO(3)/SLERP vs 欧拉)</text>')

    # --- Left Panel: 6-axis velocity ratio |dq_i|*s_dot_max / v_max ---
    dqs = [60.0, 30.0, -45.0, 0.0, 60.0, 90.0]
    s_dot = 2.0 / 3.0
    v_sync = [abs(d) * s_dot for d in dqs]  # [40, 20, 30, 0, 40, 60]
    lx0, ly0, lw, lh = 58.0, 322.0, 356.0, 238.0
    my_v = lambda v: ly0 - (v / 70.0) * lh

    for val in [0, 20, 40, 60]:
        yy = my_v(val)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val}</text>')
    y_lim = my_v(60.0)
    parts.append(f'  <line x1="{lx0:.1f}" y1="{y_lim:.1f}" x2="{lx0+lw:.1f}" y2="{y_lim:.1f}" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{lx0+8:.1f}" y="{y_lim-6:.1f}" text-anchor="start" font-size="12" font-weight="600" fill="#dc2626">统一速度上限 v_m = 60°/s</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+6:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0+6:.1f}" y="{ly0-lh-8:.1f}" font-size="12" fill="#1e293b">同步峰值角速度 (°/s)</text>')

    bar_w = 34.0
    gap = lw / 6.0
    for i, (dq, vs) in enumerate(zip(dqs, v_sync)):
        cx = lx0 + (i + 0.5) * gap
        bh = (vs / 70.0) * lh
        fill = "#dc2626" if i == 5 else ("#94a3b8" if i == 3 else "#2563eb")
        if bh > 0:
            parts.append(f'  <rect x="{cx-bar_w/2:.1f}" y="{ly0-bh:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="4" fill="{fill}" fill-opacity="0.85"/>')
            parts.append(f'  <text x="{cx:.1f}" y="{ly0-bh-6:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{fill}">{vs:.0f}</text>')
        else:
            parts.append(f'  <text x="{cx:.1f}" y="{ly0-8:.1f}" text-anchor="middle" font-size="12" fill="#64748b">跳过</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1e293b">J{i+1}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{ly0+29:.1f}" text-anchor="middle" font-size="12" fill="#64748b">Δ={dq:+.0f}°</text>')

    parts.append('  <rect x="122" y="132" width="210" height="36" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    parts.append('  <text x="227" y="147" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">第6轴瓶颈：ṡ_max = 60/90 = 2/3 s⁻¹</text>')
    parts.append('  <text x="227" y="161" text-anchor="middle" font-size="12" fill="#475569">零位移轴 J4 不参与除法，全轴同时到达</text>')
    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">非瓶颈轴按比例降速协同；时间放慢 α 倍使惯性/科氏力矩按 1/α² 下降</text>')

    # --- Right Panel: Normalized angular velocity ||w(s)|| / ||phi_rel|| ---
    R0 = Rotation.from_euler("ZYX", [15.0, 20.0, -10.0], degrees=True)
    Rf = Rotation.from_euler("ZYX", [110.0, 72.0, 85.0], degrees=True)
    e0 = R0.as_euler("ZYX", degrees=False)
    ef = Rf.as_euler("ZYX", degrees=False)
    phi_rel = Rotation.from_matrix(R0.as_matrix().T @ Rf.as_matrix()).as_rotvec()
    phi_norm = float(np.linalg.norm(phi_rel))

    ss = np.linspace(0.01, 0.99, 99)
    ds = 1e-4
    w_eul = np.zeros_like(ss)
    for k, s in enumerate(ss):
        Rm = Rotation.from_euler("ZYX", (1.0 - s + ds) * e0 + (s - ds) * ef).as_matrix()
        Rp = Rotation.from_euler("ZYX", (1.0 - s - ds) * e0 + (s + ds) * ef).as_matrix()
        drot = Rotation.from_matrix(Rm.T @ Rp).as_rotvec()
        w_eul[k] = float(np.linalg.norm(drot) / (2.0 * ds)) / phi_norm
    w_so3 = np.ones_like(ss)

    rx0, ry0, rw, rh = 524.0, 322.0, 344.0, 238.0
    w_min, w_max = 0.4, 1.72
    mx_r = lambda s: rx0 + s * rw
    my_r = lambda w: ry0 - ((w - w_min) / (w_max - w_min)) * rh

    for wv in [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]:
        yy = my_r(wv)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{wv:.1f}</text>')
    for sv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = mx_r(sv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{sv:.2g}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">路径进度 s ∈ [0,1]</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-8:.1f}" font-size="12" fill="#1e293b">归一化角速度 ||ω|| / ||φ||</text>')

    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.6" points="{_polyline(ss, w_so3, mx_r, my_r, w_min, w_max)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.3" stroke-dasharray="6,3" points="{_polyline(ss, w_eul, mx_r, my_r, w_min, w_max)}"/>')

    parts.append('  <rect x="540" y="256" width="236" height="44" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    parts.append('  <line x1="549" y1="271" x2="571" y2="271" stroke="#0d9488" stroke-width="2.6"/>')
    parts.append('  <text x="577" y="274.5" font-size="12" font-weight="600" fill="#0f766e">SO(3) Exp/Log 与四元数 SLERP（恒定=1.0）</text>')
    parts.append('  <line x1="549" y1="289" x2="571" y2="289" stroke="#dc2626" stroke-width="2.3" stroke-dasharray="5,3"/>')
    parts.append('  <text x="577" y="292.5" font-size="12" font-weight="600" fill="#dc2626">欧拉角 ZYX 线性插值（非恒速畸变）</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">SO(3) 测地线与最短弧 SLERP 严格等价且沿定轴恒速，欧拉角插值破坏物理旋转律</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">多轴以瓶颈轴共用总时长 T，时间放慢 α 倍力矩降 1/α²；SLERP 沿 SO(3) 测地线恒速旋转</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. cspace_rrt_and_rewire.svg
# ---------------------------------------------------------------------------
def build_cspace_rrt_and_rewire_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. 构型空间 𝒞_free 与 RRT 避障树扩展</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. RRT* ChooseParent 与 Rewire 局部降本</text>')

    # Run deterministic RRT matching test_cspace_collision_and_rrt_rewire
    obs_c = np.array([5.0, 5.0])
    obs_r = 2.0

    def edge_free(p1: np.ndarray, p2: np.ndarray, n_chk: int = 35) -> bool:
        for s in np.linspace(0.0, 1.0, n_chk):
            if np.linalg.norm((1.0 - s) * p1 + s * p2 - obs_c) <= obs_r + 1e-6:
                return False
        return True

    rng = np.random.default_rng(7)
    start, goal, eta = np.array([1.0, 5.0]), np.array([9.0, 5.0]), 0.8
    nodes, parents = [start], [-1]
    goal_idx = None
    for _ in range(400):
        q_rand = goal.copy() if rng.random() < 0.15 else rng.uniform(0.5, 9.5, size=2)
        near_i = int(np.argmin([np.linalg.norm(n - q_rand) for n in nodes]))
        d = q_rand - nodes[near_i]
        nd = float(np.linalg.norm(d))
        if nd < 1e-9:
            continue
        q_new = nodes[near_i] + min(eta, nd) * d / nd
        if edge_free(nodes[near_i], q_new):
            nodes.append(q_new)
            parents.append(near_i)
            if np.linalg.norm(q_new - goal) <= eta and edge_free(q_new, goal):
                nodes.append(goal)
                parents.append(len(nodes) - 2)
                goal_idx = len(nodes) - 1
                break

    lx0, ly0, lw, lh = 56.0, 326.0, 350.0, 250.0
    mx_l = lambda x: lx0 + (x / 10.0) * lw
    my_l = lambda y: ly0 - (y / 10.0) * lh

    for val in [0, 2, 4, 6, 8, 10]:
        xx, yy = mx_l(val), my_l(val)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val}</text>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+14:.1f}" text-anchor="middle" font-size="12" fill="#475569">{val}</text>')

    parts.append(f'  <rect x="{lx0:.1f}" y="{ly0-lh:.1f}" width="{lw:.1f}" height="{lh:.1f}" fill="none" stroke="#1e293b" stroke-width="1.3"/>')
    parts.append(f'  <text x="{lx0+lw:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">q₁</text>')
    parts.append(f'  <text x="{lx0+6:.1f}" y="{ly0-lh-7:.1f}" font-size="12" fill="#1e293b">q₂</text>')

    # Obstacle circle (note rx, ry scale differently -> ellipse for exact C-space metric)
    parts.append(f'  <ellipse cx="{mx_l(5.0):.1f}" cy="{my_l(5.0):.1f}" rx="{2.0/10.0*lw:.1f}" ry="{2.0/10.0*lh:.1f}" fill="#fee2e2" stroke="#dc2626" stroke-width="1.8"/>')
    parts.append(f'  <text x="{mx_l(5.0):.1f}" y="{my_l(5.0)+4:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#991b1b">𝒞_obs (r=2)</text>')

    # Tree edges
    for i in range(1, len(nodes)):
        p = nodes[parents[i]]
        q = nodes[i]
        parts.append(f'  <line x1="{mx_l(p[0]):.1f}" y1="{my_l(p[1]):.1f}" x2="{mx_l(q[0]):.1f}" y2="{my_l(q[1]):.1f}" stroke="#60a5fa" stroke-width="1.2"/>')

    # Winning path
    win_pts = []
    cur = goal_idx
    while cur is not None and cur != -1:
        pt = nodes[cur]
        win_pts.append(f"{mx_l(pt[0]):.1f},{my_l(pt[1]):.1f}")
        cur = parents[cur]
    parts.append(f'  <polyline fill="none" stroke="#16a34a" stroke-width="2.8" points="{" ".join(win_pts)}"/>')

    parts.append(f'  <circle cx="{mx_l(1.0):.1f}" cy="{my_l(5.0):.1f}" r="5.5" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{mx_l(1.0):.1f}" y="{my_l(5.0)-10:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1d4ed8">起点</text>')
    parts.append(f'  <circle cx="{mx_l(9.0):.1f}" cy="{my_l(5.0):.1f}" r="5.5" fill="#16a34a" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{mx_l(9.0):.1f}" y="{my_l(5.0)-10:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#15803d">终点</text>')
    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">树按步长 η=0.8 逐边连检扩展，首次连通后仍需平滑与时间参数化</text>')

    # --- Right Panel: RRT* Rewire exact 4-node geometry ---
    rx0, ry0, rw, rh = 520.0, 326.0, 344.0, 250.0
    mx_r = lambda x: rx0 + ((x + 0.8) / 4.8) * rw
    my_r = lambda y: ry0 - ((y + 0.6) / 4.5) * rh

    for val in [0, 1, 2, 3]:
        parts.append(f'  <line x1="{mx_r(val):.1f}" y1="{ry0:.1f}" x2="{mx_r(val):.1f}" y2="{ry0-rh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{mx_r(val):.1f}" y="{ry0+14:.1f}" text-anchor="middle" font-size="12" fill="#475569">{val}</text>')
        parts.append(f'  <line x1="{rx0:.1f}" y1="{my_r(val):.1f}" x2="{rx0+rw:.1f}" y2="{my_r(val):.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{my_r(val)+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val}</text>')

    parts.append(f'  <rect x="{rx0:.1f}" y="{ry0-rh:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="none" stroke="#1e293b" stroke-width="1.3"/>')

    # Circle of neighbor radius R around q_new=(2, 1) cleanly inside plot box
    parts.append(f'  <ellipse cx="{mx_r(2.0):.1f}" cy="{my_r(1.0):.1f}" rx="{1.45/4.8*rw:.1f}" ry="{1.55/4.5*rh:.1f}" fill="#dbeafe" fill-opacity="0.30" stroke="#2563eb" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{mx_r(2.70):.1f}" y="{my_r(0.15):.1f}" font-size="12" fill="#1d4ed8">邻域 r_n</text>')

    # Root -> Detour (0,3) -> Child (2,3) [dropped edge dashed red]
    parts.append(f'  <line x1="{mx_r(0):.1f}" y1="{my_r(0):.1f}" x2="{mx_r(0):.1f}" y2="{my_r(3):.1f}" stroke="#64748b" stroke-width="2.0" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="{mx_r(0)-7:.1f}" y="{my_r(1.5):.1f}" text-anchor="end" font-size="12" fill="#475569">3.00</text>')
    parts.append(f'  <line x1="{mx_r(0):.1f}" y1="{my_r(3):.1f}" x2="{mx_r(2):.1f}" y2="{my_r(3):.1f}" stroke="#dc2626" stroke-width="1.9" stroke-dasharray="5,3"/>')
    parts.append(f'  <text x="{mx_r(1.0):.1f}" y="{my_r(3.0)+15:.1f}" text-anchor="middle" font-size="12" fill="#dc2626">剪除旧父边 (旧成本 5.00)</text>')

    # Root -> q_new(2,1) -> q_child(2,3)
    parts.append(f'  <line x1="{mx_r(0):.1f}" y1="{my_r(0):.1f}" x2="{mx_r(2):.1f}" y2="{my_r(1):.1f}" stroke="#2563eb" stroke-width="2.4" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <text x="{mx_r(1.1):.1f}" y="{my_r(0.32):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1d4ed8">√5 ≈ 2.24</text>')
    parts.append(f'  <line x1="{mx_r(2):.1f}" y1="{my_r(1):.1f}" x2="{mx_r(2):.1f}" y2="{my_r(3):.1f}" stroke="#16a34a" stroke-width="2.6" marker-end="url(#arrow-green)"/>')
    parts.append(f'  <text x="{mx_r(2.1):.1f}" y="{my_r(2.15):.1f}" font-size="12" font-weight="700" fill="#15803d">+2.00 重连</text>')
    parts.append(f'  <text x="{mx_r(2.1):.1f}" y="{my_r(1.82):.1f}" font-size="12" font-weight="600" fill="#15803d">新成本 4.24 &lt; 5.00</text>')

    for px, py, col, lbl, dx, dy, anc in [
        (0, 0, "#1e293b", "q_root (0,0)", 8, 16, "start"),
        (0, 3, "#64748b", "q_detour (0,3)", 0, -10, "middle"),
        (2, 1, "#2563eb", "q_new (2,1)", 10, 4, "start"),
        (2, 3, "#16a34a", "q_child (2,3)", 0, -10, "middle"),
    ]:
        parts.append(f'  <circle cx="{mx_r(px):.1f}" cy="{my_r(py):.1f}" r="5.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'  <text x="{mx_r(px)+dx:.1f}" y="{my_r(py)+dy:.1f}" text-anchor="{anc}" font-size="12" font-weight="700" fill="{col}">{lbl}</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">RRT* 接入 q_new 后重连邻域子节点，在足够迭代后趋向渐近最优</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">全连杆扫掠碰撞检测定义 𝒞_free；RRT* 通过 ChooseParent 与 Rewire 持续缩短路径成本</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4. trot_phase_and_swing_traj.svg
# ---------------------------------------------------------------------------
def build_trot_phase_and_swing_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. 对角小跑步态时序 (T=0.40s, β_s=0.60, 重叠20%)</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. 摆动相正弦平方轨迹与边界导数阶跃</text>')

    # --- Left Panel: Gait timing over [0, 0.60 s] ---
    lx0, ly0, lw, lh = 94.0, 314.0, 318.0, 224.0
    t_tot = 0.60
    mx_l = lambda t: lx0 + (t / t_tot) * lw

    # Shade 4-leg overlap bands: [0, 0.04], [0.20, 0.24], [0.40, 0.44]
    for t_a, t_b in [(0.0, 0.04), (0.20, 0.24), (0.40, 0.44)]:
        xa, xb = mx_l(t_a), mx_l(t_b)
        parts.append(f'  <rect x="{xa:.1f}" y="{ly0-lh:.1f}" width="{xb-xa:.1f}" height="{lh:.1f}" fill="#fef3c7" fill-opacity="0.85"/>')
    parts.append(f'  <text x="{mx_l(0.22):.1f}" y="{ly0-lh-7:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">四腿重叠支撑 (每周期 20%)</text>')

    for tv in [0.0, 0.1, 0.24, 0.40, 0.60]:
        xx = mx_l(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#cbd5e1" stroke-width="1" stroke-dasharray="3,3"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:.2f}s</text>')

    legs = [("FL (φ₀=0.5)", 0.5), ("RR (φ₀=0.5)", 0.5), ("FR (φ₀=0.0)", 0.0), ("RL (φ₀=0.0)", 0.0)]
    bar_h = 28.0
    for idx, (name, off) in enumerate(legs):
        yc = ly0 - lh + 32.0 + idx * 52.0
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yc+4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{name}</text>')
        segs = [(0.0, 0.24, True), (0.24, 0.40, False), (0.40, 0.60, True)] if off == 0.0 else [
            (0.0, 0.04, True), (0.04, 0.20, False), (0.20, 0.44, True), (0.44, 0.60, False)
        ]
        for ta, tb, is_st in segs:
            xa, xb = mx_l(ta), mx_l(tb)
            col = "#2563eb" if is_st else "#94a3b8"
            op = "0.85" if is_st else "0.28"
            parts.append(f'  <rect x="{xa:.1f}" y="{yc-bar_h/2:.1f}" width="{xb-xa:.1f}" height="{bar_h:.1f}" rx="4" fill="{col}" fill-opacity="{op}" stroke="{col}" stroke-width="1"/>')
            if xb - xa > 44:
                lbl = "支撑 Stance" if is_st else "摆动 Swing"
                tcol = "#ffffff" if is_st else "#334155"
                parts.append(f'  <text x="{(xa+xb)/2:.1f}" y="{yc+3.5:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{tcol}">{lbl}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.3"/>')
    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">β_s=0.60>0.5 消除双腿换相瞬间支撑数突变为零的合力震荡</text>')

    # --- Right Panel: Swing z(s), zdot(s), zddot(s) normalized ---
    rx0, ry0, rw, rh = 528.0, 314.0, 336.0, 224.0
    ss = np.linspace(0.0, 1.0, 201)
    s_dot = 6.25
    z_mm = 60.0 * (np.sin(math.pi * ss) ** 2)
    zd = 0.06 * math.pi * np.sin(2.0 * math.pi * ss) * s_dot  # m/s, peak 1.178 m/s
    zdd = 2.0 * 0.06 * (math.pi**2) * np.cos(2.0 * math.pi * ss) * (s_dot**2)  # peak 46.26 m/s^2

    # Normalize each onto [-1.15, 1.15] so all 3 shapes share clean central zero line!
    mx_r = lambda s: rx0 + s * rw
    my_r = lambda val: ry0 - ((val + 1.18) / 2.36) * rh

    for val, lbl in [(-1.0, "-1.0"), (-0.5, "-0.5"), (0.0, "0.0"), (0.5, "+0.5"), (1.0, "+1.0")]:
        yy = my_r(val)
        st = "#94a3b8" if val == 0.0 else "#e2e8f0"
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{lbl}</text>')
    for sv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = mx_r(sv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{sv:.2g}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">摆动进度 s ∈ [0,1]</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-8:.1f}" font-size="12" fill="#1e293b">归一化物理量 (除以各自峰值)</text>')

    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{_polyline(ss, z_mm/60.0, mx_r, my_r, -1.18, 1.18)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="{_polyline(ss, zd/(0.06*math.pi*s_dot), mx_r, my_r, -1.18, 1.18)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="5,3" points="{_polyline(ss, zdd/(2*0.06*math.pi**2*s_dot**2), mx_r, my_r, -1.18, 1.18)}"/>')

    parts.append(f'  <circle cx="{mx_r(0.0):.1f}" cy="{my_r(1.0):.1f}" r="3.8" fill="#dc2626"/>')
    parts.append(f'  <circle cx="{mx_r(1.0):.1f}" cy="{my_r(1.0):.1f}" r="3.8" fill="#dc2626"/>')
    parts.append(f'  <text x="{mx_r(0.05):.1f}" y="{my_r(1.04):.1f}" font-size="12" font-weight="600" fill="#dc2626">az 起止跳变 +46.3 m/s²</text>')

    parts.append('  <rect x="534" y="252" width="154" height="54" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    for idx, (col, dash, lbl) in enumerate([
        ("#2563eb", "", "高度 Δz (峰值 6.0 cm)"),
        ("#0d9488", "", "垂向速度 vz (端0, 峰1.18)"),
        ("#dc2626", 'stroke-dasharray="5,3"', "垂向加速度 az (端非零跳变)"),
    ]):
        yy = 266 + idx * 16
        parts.append(f'  <line x1="541" y1="{yy}" x2="558" y2="{yy}" stroke="{col}" stroke-width="2.2" {dash}/>')
        parts.append(f'  <text x="563" y="{yy+3.5:.1f}" font-size="12" fill="#1e293b">{lbl}</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">起落点垂速归零减冲击；但加速度非零且交界 x 速从 -0.50→+0.75 m/s 跳变</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">占空比 β_s=0.60 留出四足重叠支撑期消除零支撑突变；正弦平方摆动起落点垂速归零</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 5. raibert_yaw_and_terrain_adapt.svg
# ---------------------------------------------------------------------------
def build_raibert_yaw_and_terrain_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. 俯视几何转向与横滚锁存落足点分布 (ψ̇_d&gt;0)</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. 慢时标泄漏积分地形腿高响应 (τ_a=2.0s)</text>')

    # --- Left Panel: Top-down quadruped hips + tangent yaw vectors ---
    cx, cy = 216.0, 212.0
    scale = 420.0  # 1m -> 420px; ±0.20m -> ±84px, ±0.15m -> ±63px
    # Body frame: x up (+forward), y left (Wait: let's make standard top-down: x right=forward, y up=left!)
    mx_b = lambda x: cx + x * scale
    my_b = lambda y: cy - y * scale

    parts.append(f'  <rect x="{mx_b(-0.22):.1f}" y="{my_b(0.17):.1f}" width="{0.44*scale:.1f}" height="{0.34*scale:.1f}" rx="12" fill="#e2e8f0" fill-opacity="0.45" stroke="#64748b" stroke-width="1.5"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx+46:.1f}" y2="{cy:.1f}" stroke="#1e293b" stroke-width="1.6" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{cy-40:.1f}" stroke="#1e293b" stroke-width="1.6" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{cx+50:.1f}" y="{cy+4:.1f}" font-size="12" font-weight="700" fill="#1e293b">x (前)</text>')
    parts.append(f'  <text x="{cx+6:.1f}" y="{cy-38:.1f}" font-size="12" font-weight="700" fill="#1e293b">y (左)</text>')
    # CCW rotation arc
    parts.append(f'  <path d="M {cx+24:.1f} {cy-14:.1f} A 28 28 0 0 0 {cx-14:.1f} {cy-24:.1f}" fill="none" stroke="#7c3aed" stroke-width="2.0" marker-end="url(#arrow-purple)"/>')
    parts.append(f'  <text x="{cx+26:.1f}" y="{cy-22:.1f}" font-size="12" font-weight="700" fill="#7c3aed">ψ̇_d</text>')

    hips = [
        ("FL", 0.20, 0.15, -16, 15),
        ("FR", 0.20, -0.15, -16, -10),
        ("RL", -0.20, 0.15, 16, 15),
        ("RR", -0.20, -0.15, 16, -10),
    ]
    vec_scale = 2100.0  # 0.024 m -> 50.4 px
    for name, hx, hy, ox, oy in hips:
        px, py = mx_b(hx), my_b(hy)
        vx, vy = -hy * 0.12, hx * 0.12  # k_yaw=1, psi_dot=0.5, T_st=0.24 => coeff=0.12
        ex, ey = px + vx * vec_scale, py - vy * vec_scale
        parts.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="#1e293b"/>')
        parts.append(f'  <text x="{px+ox:.1f}" y="{py+oy:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">{name}</text>')
        parts.append(f'  <line x1="{px:.1f}" y1="{py:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="#2563eb" stroke-width="2.4" marker-end="url(#arrow-blue)"/>')
        parts.append(f'  <text x="{ex+4 if vx>=0 else ex-4:.1f}" y="{ey-6 if vy>=0 else ey+12:.1f}" text-anchor="{"start" if vx>=0 else "end"}" font-size="12" font-weight="600" fill="#1d4ed8">({vx*100:+.1f},{vy*100:+.1f})cm</text>')

    # Show lateral latched Raibert offset on FR swing example
    fr_px, fr_py = mx_b(0.20), my_b(-0.15)
    parts.append(f'  <line x1="{fr_px:.1f}" y1="{fr_py:.1f}" x2="{fr_px:.1f}" y2="{fr_py-0.024*vec_scale:.1f}" stroke="#0d9488" stroke-width="2.2" stroke-dasharray="4,2" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <text x="{fr_px-6:.1f}" y="{fr_py-34:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#0f766e">Δy_R=+2.4cm</text>')
    parts.append(f'  <text x="{fr_px-8:.1f}" y="{fr_py+24:.1f}" text-anchor="end" font-size="12" fill="#0f766e">(起摆锁存)</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">四足切向修正 [-h_y, h_x] 构成纯力偶转向；摆动锁存滤除高频 IMU 抖动</text>')

    # --- Right Panel: Slow terrain adaptation s_p(t) and leg height offset ---
    rx0, ry0, rw, rh = 528.0, 314.0, 336.0, 224.0
    ts = np.linspace(0.0, 8.0, 161)
    k_a, tau_a = 1.2, 2.0
    err = math.radians(5.0)
    sp_ss = k_a * tau_a * err
    sp = sp_ss * (1.0 - np.exp(-ts / tau_a))
    dz_front_cm = -sp * 0.20 * 100.0  # up to -4.19 cm
    dz_rear_cm = +sp * 0.20 * 100.0   # up to +4.19 cm

    mx_r = lambda t: rx0 + (t / 8.0) * rw
    my_r = lambda cm: ry0 - ((cm + 5.2) / 10.4) * rh

    for val in [-4, -2, 0, 2, 4]:
        yy = my_r(val)
        st = "#94a3b8" if val == 0 else "#e2e8f0"
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val:+d}</text>')
    for tv in [0, 2, 4, 6, 8]:
        xx = mx_r(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv}s</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">时间 t (s)</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-8:.1f}" font-size="12" fill="#1e293b">腿高调整 Δz_i (cm)</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{my_r(4.19):.1f}" x2="{rx0+rw:.1f}" y2="{my_r(4.19):.1f}" stroke="#0d9488" stroke-width="1" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{my_r(-4.19):.1f}" x2="{rx0+rw:.1f}" y2="{my_r(-4.19):.1f}" stroke="#dc2626" stroke-width="1" stroke-dasharray="4,3"/>')
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.5" points="{_polyline(ts, dz_rear_cm, mx_r, my_r, -5.2, 5.2)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.5" points="{_polyline(ts, dz_front_cm, mx_r, my_r, -5.2, 5.2)}"/>')

    parts.append(f'  <text x="{mx_r(5.0):.1f}" y="{my_r(4.45):.1f}" font-size="12" font-weight="600" fill="#0f766e">后腿稳态 +4.19 cm</text>')
    parts.append(f'  <text x="{mx_r(5.0):.1f}" y="{my_r(-3.45):.1f}" font-size="12" font-weight="600" fill="#dc2626">前腿稳态 -4.19 cm</text>')
    parts.append('  <rect x="546" y="180" width="166" height="36" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    parts.append('  <text x="629" y="195" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">截止频率 f_c ≈ 0.08 Hz</text>')
    parts.append('  <text x="629" y="209" text-anchor="middle" font-size="12" fill="#475569">与快速 VMC 姿态力矩环完全解耦</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">5° 坡度稳态偏移 s_p = k_a τ_a Δθ ≈ 0.209 rad；工程中需对上下限幅</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">切向落足点修正 [-h_y, h_x] 生成纯偏航力偶；泄漏积分在坡道慢时标自适应机身仰角</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 6. stanley_geometry_and_convergence.svg
# ---------------------------------------------------------------------------
def build_stanley_geometry_and_convergence_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. Stanley 前轴参考点与航向/横向误差几何</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. 速度与低速软化参数对横向收敛的影响</text>')

    # --- Left Panel: Front-axle Stanley geometry schematic ---
    # Reference horizontal path at y=110 (svg coords, left-to-right path tangent psi=0)
    ypath = 112.0
    parts.append(f'  <line x1="48" y1="{ypath:.1f}" x2="404" y2="{ypath:.1f}" stroke="#2563eb" stroke-width="2.5" stroke-dasharray="7,4" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <text x="396" y="{ypath-10:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#1d4ed8">参考路径 (切向 ψ_path)</text>')

    # Rear point (x, y) & Front axle (xf, yf) rotated upward-right toward path (car on right/below path -> right-signed e > 0!)
    rx, ry = 110.0, 268.0
    L_px = 148.0
    theta_deg = 22.0  # body heading tilted +22 deg CCW toward path
    theta = math.radians(theta_deg)
    fx = rx + L_px * math.cos(theta)
    fy = ry - L_px * math.sin(theta)

    # Vehicle chassis bar & rear/front wheels
    parts.append(f'  <line x1="{rx:.1f}" y1="{ry:.1f}" x2="{fx:.1f}" y2="{fy:.1f}" stroke="#1e293b" stroke-width="4.0"/>')
    parts.append(f'  <circle cx="{rx:.1f}" cy="{ry:.1f}" r="5.5" fill="#64748b"/>')
    parts.append(f'  <text x="{rx:.1f}" y="{ry+18:.1f}" text-anchor="middle" font-size="12" fill="#475569">定位参考点 (x,y)</text>')
    parts.append(f'  <circle cx="{fx:.1f}" cy="{fy:.1f}" r="6.0" fill="#dc2626"/>')
    parts.append(f'  <text x="{fx-4:.1f}" y="{fy+26:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">前轴 (x_f,y_f)</text>')
    parts.append(f'  <text x="{(rx+fx)/2 - 14:.1f}" y="{(ry+fy)/2 - 16:.1f}" font-size="12" font-weight="600" fill="#1e293b">轴距 L</text>')

    # Heading extension dashed line + path parallel dashed line at front axle
    ext = 85.0
    parts.append(f'  <line x1="{fx:.1f}" y1="{fy:.1f}" x2="{fx+ext*math.cos(theta):.1f}" y2="{fy-ext*math.sin(theta):.1f}" stroke="#475569" stroke-width="1.4" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{fx:.1f}" y1="{fy:.1f}" x2="{fx+ext:.1f}" y2="{fy:.1f}" stroke="#60a5fa" stroke-width="1.4" stroke-dasharray="4,3"/>')

    # Steering wheel direction vector: delta = psi_e + atan(Ke/v) -> tilted slightly more CCW (22 + 18 = 40 deg or -22 + 38 = 16 deg)
    # Note: here theta=+22 deg so psi_e = 0 - 22 = -22 deg; with e>0 large, arctan=+38 deg => delta=+16 deg => theta+delta = +38 deg!
    steer_ang = math.radians(38.0)
    parts.append(f'  <line x1="{fx:.1f}" y1="{fy:.1f}" x2="{fx+76*math.cos(steer_ang):.1f}" y2="{fy-76*math.sin(steer_ang):.1f}" stroke="#16a34a" stroke-width="2.6" marker-end="url(#arrow-green)"/>')
    parts.append(f'  <text x="{fx+76*math.cos(steer_ang)+6:.1f}" y="{fy-76*math.sin(steer_ang)+3:.1f}" font-size="12" font-weight="700" fill="#15803d">前轮合方向 (θ+δ)</text>')
    parts.append(f'  <text x="{fx+56:.1f}" y="{fy-12:.1f}" font-size="12" fill="#475569">ψ_e + arctan(Ke/v)</text>')

    # Orthogonal cross-track error e between front axle and path (label cleanly on left of arrow)
    parts.append(f'  <line x1="{fx:.1f}" y1="{ypath:.1f}" x2="{fx:.1f}" y2="{fy:.1f}" stroke="#d97706" stroke-width="2.2" marker-start="url(#arrow-amber)" marker-end="url(#arrow-amber)"/>')
    parts.append(f'  <rect x="{fx-90:.1f}" y="{(ypath+fy)/2 - 11:.1f}" width="82" height="20" rx="4" fill="#ffffff" fill-opacity="0.93" stroke="#f59e0b"/>')
    parts.append(f'  <text x="{fx-49:.1f}" y="{(ypath+fy)/2 + 3:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">横向误差 e</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">上车须用 CT_SIGN 实测放偏核对 e 与 δ 正负约定（避免左右反打）</text>')

    # --- Right Panel: Closed-loop convergence e(t) for v=0.4, v=2.0, v=0.05(softened) ---
    def sim_e(v: float, ks: float = 0.0, K: float = 1.5, e0: float = 0.30, T_tot: float = 2.5):
        L, dt = 0.205, 0.002
        n = int(T_tot / dt)
        ts_arr = np.linspace(0.0, T_tot, n + 1)
        yf, th = -e0, 0.0
        es = np.zeros(n + 1)
        for k in range(n + 1):
            e = -yf
            delta = -th + math.atan2(K * e, v + ks)
            es[k] = e
            if k < n:
                yf += v * math.sin(th + delta) * dt
                th += (v / L) * math.tan(delta) * dt
        return ts_arr, es

    t1, e_fast = sim_e(2.0, ks=0.0)
    _, e_slow = sim_e(0.4, ks=0.0)
    _, e_soft = sim_e(0.05, ks=0.5)

    rx0, ry0, rw, rh = 524.0, 322.0, 344.0, 238.0
    mx_r = lambda t: rx0 + (t / 2.5) * rw
    my_r = lambda e: ry0 - ((e + 0.08) / 0.42) * rh

    for ev in [0.0, 0.1, 0.2, 0.3]:
        yy = my_r(ev)
        st = "#94a3b8" if ev == 0.0 else "#e2e8f0"
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{ev:.1f}</text>')
    for tv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        xx = mx_r(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">时间 t (s)</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-8:.1f}" font-size="12" fill="#1e293b">横向误差 e (m)</text>')

    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{_polyline(t1, e_fast, mx_r, my_r, -0.08, 0.34)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.2" stroke-dasharray="5,3" points="{_polyline(t1, e_slow, mx_r, my_r, -0.08, 0.34)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#d97706" stroke-width="2.2" points="{_polyline(t1, e_soft, mx_r, my_r, -0.08, 0.34)}"/>')

    parts.append('  <rect x="632" y="138" width="224" height="58" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    for idx, (col, dash, lbl) in enumerate([
        ("#2563eb", "", "v=2.0 m/s（小转角高垂向收敛率）"),
        ("#0d9488", 'stroke-dasharray="5,3"', "v=0.4 m/s（大转角饱和受限收敛）"),
        ("#d97706", "", "v=0.05, k_s=0.5（软化防奇异）"),
    ]):
        yy = 152 + idx * 17
        parts.append(f'  <line x1="642" y1="{yy}" x2="662" y2="{yy}" stroke="{col}" stroke-width="2.2" {dash}/>')
        parts.append(f'  <text x="667" y="{yy+3.5:.1f}" font-size="12" fill="#1e293b">{lbl}</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">分母 v+k_s 兼顾高速稳定性与低速防奇异；高速需配合角速度阻尼</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">前轴误差与 CT_SIGN 决定收敛极性；低速软化 v+k_s 消除零速奇异并保持大误差切入</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "poly_vs_scurve_profiles.svg": build_poly_vs_scurve_svg,
        "multi_axis_sync_and_slerp.svg": build_multi_axis_sync_and_slerp_svg,
        "cspace_rrt_and_rewire.svg": build_cspace_rrt_and_rewire_svg,
        "trot_phase_and_swing_traj.svg": build_trot_phase_and_swing_svg,
        "raibert_yaw_and_terrain_adapt.svg": build_raibert_yaw_and_terrain_svg,
        "stanley_geometry_and_convergence.svg": build_stanley_geometry_and_convergence_svg,
    }
    for name, fn in builders.items():
        svg_text = fn()
        ET.fromstring(svg_text)
        out = FIG_DIR / name
        out.write_text(svg_text, encoding="utf-8")
        print(f"[OK] {out}")


if __name__ == "__main__":
    main()
