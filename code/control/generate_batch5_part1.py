"""生成第五批控制理论与算法矢量图（Part 1：SVG 1–6）。

输出目录: docs/assets/figures/
1. error_dynamics_and_msd_pid.svg    — 平衡点前馈残差效应与 MSD 阻尼比/Routh-Hurwitz 稳定性边界
2. digital_pid_antiwindup_cascade.svg — 饱和抗积分反计算对比与串级 PID 内外环带宽分离
3. pdg_vs_ctc_tracking.svg           — 2R 纯PD/PD+G/CTC 轨迹跟踪对比与惯量失配误差相图
4. osc_dynamic_nullspace.svg         — 运动学零空间泄漏 vs 动态一致零空间解耦与操作空间惯量椭圆
5. impedance_admittance_hybrid.svg   — 阻抗/导纳因果对比与刚性墙失稳及正交力位混控几何分解
6. vmc_grasp_friction_cone.svg       — 四足机身 6D VMC 虚拟力矩与摩擦锥投影残差对比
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


def _polyline(xs: np.ndarray, ys: np.ndarray, map_x, map_y, y_min: float, y_max: float, clip: bool = True) -> str:
    pts = []
    for xv, yv in zip(xs, ys):
        if clip:
            yv_c = float(np.clip(yv, y_min - 0.08 * (y_max - y_min), y_max + 0.08 * (y_max - y_min)))
            pts.append(f"{map_x(float(xv)):.1f},{map_y(yv_c):.1f}")
        elif y_min <= yv <= y_max:
            pts.append(f"{map_x(float(xv)):.1f},{map_y(float(yv)):.1f}")
    return " ".join(pts)


# ---------------------------------------------------------------------------
# 1. error_dynamics_and_msd_pid.svg
# ---------------------------------------------------------------------------
def build_error_dynamics_and_msd_pid_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 一般误差动力学：平衡前馈零残差 vs 残差偏移 (r≠0)</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. MSD (m=2, b=3) 阻尼比扫频与 I 项 Routh 边界</text>')

    # --- 左面板：x(t) 响应对比 (无前馈 / r != 0 残差 / r = 0 精确平衡前馈) ---
    lx0, ly0, lw, lh = 64.0, 326.0, 344.0, 236.0
    t_max, y_min, y_max = 3.0, 0.0, 1.35
    lx = lambda v: lx0 + (v / t_max) * lw
    ly = lambda v: ly0 - ((v - y_min) / (y_max - y_min)) * lh

    for xt in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        gx = lx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly(y_max):.1f}" x2="{gx:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ly0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.1f}</text>')
    for yt in [0.0, 0.4, 0.8, 1.0, 1.2]:
        gy = ly(yt)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 12:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly(y_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 + lw + 14:.1f}" y="{ly0 + 4:.1f}" font-size="12" fill="#334155">t(s)</text>')
    parts.append(f'  <text x="{lx0 - 4:.1f}" y="{ly(y_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">q(t)</text>')

    # 期望阶跃参考 q_d = 1.0
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly(1.0):.1f}" x2="{lx0 + lw:.1f}" y2="{ly(1.0):.1f}" stroke="#475569" stroke-width="1.3" stroke-dasharray="5,4"/>')

    # m=1, b=2.5, k=4.0, q_d=1.0, kp=16.0, kd=4.0
    dt = 0.005
    ts = np.arange(0.0, t_max + dt, dt)

    def sim_lqr_ff(uff: float) -> np.ndarray:
        q, dq = 0.0, 0.0
        out = []
        for _ in ts:
            out.append(q)
            u = uff + 16.0 * (1.0 - q) - 4.0 * dq
            ddq = u - 2.5 * dq - 4.0 * q
            dq += ddq * dt
            q += dq * dt
        return np.array(out)

    q_exact = sim_lqr_ff(4.0)      # r = 0 -> q_ss = 1.0
    q_res = sim_lqr_ff(2.0)        # r = -2.0 -> q_ss = 0.90
    q_noff = sim_lqr_ff(0.0)       # 无前馈 -> q_ss = 0.80

    parts.append(f'  <polyline points="{_polyline(ts, q_exact, lx, ly, y_min, y_max)}" fill="none" stroke="#0d9488" stroke-width="2.5"/>')
    parts.append(f'  <polyline points="{_polyline(ts, q_res, lx, ly, y_min, y_max)}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_polyline(ts, q_noff, lx, ly, y_min, y_max)}" fill="none" stroke="#dc2626" stroke-width="2.2"/>')

    # 图例框放在右上方空白处
    parts.append('  <rect x="206" y="72" width="198" height="72" rx="6" fill="#ffffff" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('  <line x1="216" y1="88" x2="238" y2="88" stroke="#0d9488" stroke-width="2.5"/>')
    parts.append('  <text x="244" y="92" font-size="12" fill="#0f766e">精确平衡前馈 (r=0, 无静差)</text>')
    parts.append('  <line x1="216" y1="108" x2="238" y2="108" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append('  <text x="244" y="112" font-size="12" fill="#b45309">前馈残差 r=-2 (静差 0.10)</text>')
    parts.append('  <line x1="216" y1="128" x2="238" y2="128" stroke="#dc2626" stroke-width="2.2"/>')
    parts.append('  <text x="244" y="132" font-size="12" fill="#b91c1c">无前馈纯 PD (静差 0.20)</text>')

    # 静差标注箭头
    parts.append(f'  <line x1="{lx(2.75):.1f}" y1="{ly(1.0):.1f}" x2="{lx(2.75):.1f}" y2="{ly(0.80):.1f}" stroke="#dc2626" stroke-width="1.3" marker-start="url(#arrow-red)" marker-end="url(#arrow-red)"/>')
    parts.append(f'  <rect x="255" y="210" width="90" height="19" rx="3" fill="#ffffff" fill-opacity="0.92"/>')
    parts.append(f'  <text x="300" y="223" text-anchor="middle" font-size="12" fill="#b91c1c" font-weight="600">e_ss = kq_d/(k+Kp)</text>')

    # --- 右面板：MSD 例 B 阻尼比对比 + I 项 Routh-Hurwitz 越界发散 ---
    rx0, ry0, rw, rh = 522.0, 326.0, 344.0, 236.0
    t_max_r, y_min_r, y_max_r = 2.6, 0.0, 2.75
    rx = lambda v: rx0 + (v / t_max_r) * rw
    ry = lambda v: ry0 - ((v - y_min_r) / (y_max_r - y_min_r)) * rh

    for xt in [0.5, 1.0, 1.5, 2.0, 2.5]:
        gx = rx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ry(y_max_r):.1f}" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.1f}</text>')
    for yt in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        gy = ry(yt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry(y_max_r) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 14:.1f}" y="{ry0 + 4:.1f}" font-size="12" fill="#334155">t(s)</text>')
    parts.append(f'  <text x="{rx0 - 4:.1f}" y="{ry(y_max_r) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">q(t)</text>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry(1.0):.1f}" x2="{rx0 + rw:.1f}" y2="{ry(1.0):.1f}" stroke="#475569" stroke-width="1.2" stroke-dasharray="5,4"/>')

    ts_r = np.arange(0.0, t_max_r + dt, dt)

    def sim_msd(kd_val: float, ki_val: float) -> np.ndarray:
        # 2*ddq + (3+Kd)*dq + 50*q = 50*qd + Ki*z
        q, dq, z = 0.0, 0.0, 0.0
        out = []
        for _ in ts_r:
            out.append(q)
            e = 1.0 - q
            u = 50.0 * e - kd_val * dq + ki_val * z
            z += e * dt
            ddq = (u - 3.0 * dq) / 2.0
            dq += ddq * dt
            q += dq * dt
        return np.array(out)

    y_under = sim_msd(4.0, 0.0)     # zeta = 0.35 欠阻尼
    y_crit = sim_msd(17.0, 0.0)     # zeta = 1.00 临界阻尼
    y_exb = sim_msd(10.0, 0.0)      # zeta = 0.65 (例 B)
    y_instab = sim_msd(10.0, 326.0) # Ki = 326 > 325 略越 Routh 边界呈现持续不衰减振荡

    parts.append(f'  <polyline points="{_polyline(ts_r, y_instab, rx, ry, y_min_r, y_max_r)}" fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="3,3"/>')
    parts.append(f'  <polyline points="{_polyline(ts_r, y_under, rx, ry, y_min_r, y_max_r)}" fill="none" stroke="#2563eb" stroke-width="2.1"/>')
    parts.append(f'  <polyline points="{_polyline(ts_r, y_exb, rx, ry, y_min_r, y_max_r)}" fill="none" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append(f'  <polyline points="{_polyline(ts_r, y_crit, rx, ry, y_min_r, y_max_r)}" fill="none" stroke="#7c3aed" stroke-width="2.1" stroke-dasharray="7,3"/>')

    parts.append('  <rect x="690" y="68" width="204" height="86" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('  <line x1="670" y1="84" x2="690" y2="84" stroke="#2563eb" stroke-width="2.1"/>')
    parts.append('  <text x="696" y="88" font-size="12" fill="#1d4ed8">zeta=0.35 欠阻尼超调</text>')
    parts.append('  <line x1="670" y1="103" x2="690" y2="103" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append('  <text x="696" y="107" font-size="12" fill="#0f766e">zeta=0.65 (例B Kp=50,Kd=10)</text>')
    parts.append('  <line x1="670" y1="122" x2="690" y2="122" stroke="#7c3aed" stroke-width="2.1" stroke-dasharray="7,3"/>')
    parts.append('  <text x="696" y="126" font-size="12" fill="#6d28d9">zeta=1.00 临界无超调</text>')
    parts.append('  <line x1="670" y1="141" x2="690" y2="141" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="3,3"/>')
    parts.append('  <text x="696" y="145" font-size="12" fill="#b91c1c">Ki=326 &gt; 325 越界不衰减</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">前馈消除稳态与轨迹负担，残差 r ≠ 0 决定误差平衡偏移量</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">Kp 调 wn、Kd 调阻尼，Routh 稳定要求 m*Ki &lt; (b+Kd)(k+Kp)</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">前馈承担已知参考与静态重力；闭环反馈通过等效刚度/阻尼与 Routh 边界抑制扰动与残差</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. digital_pid_antiwindup_cascade.svg
# ---------------------------------------------------------------------------
def build_digital_pid_antiwindup_cascade_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 执行器饱和积分风车效应与反计算抗饱和</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 串级 PID 内外环带宽分离比 (10x vs 1.5x)</text>')

    # --- 左面板：无抗饱和 vs 反计算抗饱和 ---
    lx0, ly0, lw, lh = 64.0, 326.0, 344.0, 236.0
    t_max, y_min, y_max = 4.5, 0.0, 1.38
    lx = lambda v: lx0 + (v / t_max) * lw
    ly = lambda v: ly0 - ((v - y_min) / (y_max - y_min)) * lh

    for xt in [1.0, 2.0, 3.0, 4.0]:
        gx = lx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly(y_max):.1f}" x2="{gx:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ly0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.1f}</text>')
    for yt in [0.0, 0.4, 0.8, 1.0, 1.2]:
        gy = ly(yt)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 12:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly(y_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 + lw + 14:.1f}" y="{ly0 + 4:.1f}" font-size="12" fill="#334155">t(s)</text>')
    parts.append(f'  <text x="{lx0 - 4:.1f}" y="{ly(y_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">q(t)</text>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly(1.0):.1f}" x2="{lx0 + lw:.1f}" y2="{ly(1.0):.1f}" stroke="#475569" stroke-width="1.2" stroke-dasharray="5,4"/>')

    dt = 0.002
    ts = np.arange(0.0, t_max + dt, dt)

    def sim_aw(aw: bool):
        q, dq, integ, q_prev = 0.0, 0.0, 0.0, 0.0
        qs, sat_flags = [], []
        for _ in ts:
            qs.append(q)
            e = 1.0 - q
            de = -(q - q_prev) / dt
            q_prev = q
            integ += e * dt
            u_raw = 30.0 * e + 35.0 * integ + 8.0 * de
            u_sat = float(np.clip(u_raw, -15.0, 15.0))
            sat_flags.append(abs(u_raw) > 15.0)
            if aw:
                integ += 5.0 * (u_sat - u_raw) * dt
            ddq = (u_sat - 1.5 * dq - 4.0 * q) / 1.0
            dq += ddq * dt
            q += dq * dt
        return np.array(qs), sat_flags

    q_nowind, flags = sim_aw(False)
    q_aw, _ = sim_aw(True)
    sat_end_t = float(ts[max(i for i, f in enumerate(flags) if f)]) if any(flags) else 0.5
    parts.append(f'  <rect x="{lx0:.1f}" y="{ly(y_max):.1f}" width="{lx(sat_end_t) - lx0:.1f}" height="{ly0 - ly(y_max):.1f}" fill="#fee2e2" fill-opacity="0.45"/>')
    parts.append(f'  <rect x="{lx(sat_end_t) + 6:.1f}" y="82" width="46" height="18" rx="3" fill="#fef2f2" stroke="#fca5a5"/>')
    parts.append(f'  <text x="{lx(sat_end_t) + 29:.1f}" y="95" text-anchor="middle" font-size="12" fill="#b91c1c" font-weight="600">饱和区</text>')

    parts.append(f'  <polyline points="{_polyline(ts, q_nowind, lx, ly, y_min, y_max)}" fill="none" stroke="#dc2626" stroke-width="2.4"/>')
    parts.append(f'  <polyline points="{_polyline(ts, q_aw, lx, ly, y_min, y_max)}" fill="none" stroke="#0d9488" stroke-width="2.5"/>')

    # 图例与超调标注
    i_peak = int(np.argmax(q_nowind))
    parts.append(f'  <circle cx="{lx(float(ts[i_peak])):.1f}" cy="{ly(float(q_nowind[i_peak])):.1f}" r="3.8" fill="#dc2626"/>')
    parts.append('  <rect x="202" y="218" width="202" height="62" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('  <line x1="212" y1="238" x2="234" y2="238" stroke="#dc2626" stroke-width="2.4"/>')
    parts.append('  <text x="240" y="242" font-size="12" fill="#b91c1c">无抗饱和: 积分深饱和超调 &gt;19%</text>')
    parts.append('  <line x1="212" y1="260" x2="234" y2="260" stroke="#0d9488" stroke-width="2.5"/>')
    parts.append('  <text x="240" y="264" font-size="12" fill="#0f766e">Back-calculation 反计算平滑收敛</text>')

    # --- 右面板：串级 PID 内外环带宽比对比 ---
    rx0, ry0, rw, rh = 522.0, 326.0, 344.0, 236.0
    t_max_r, y_min_r, y_max_r = 2.0, 0.0, 1.45
    rx = lambda v: rx0 + (v / t_max_r) * rw
    ry = lambda v: ry0 - ((v - y_min_r) / (y_max_r - y_min_r)) * rh

    for xt in [0.5, 1.0, 1.5, 2.0]:
        gx = rx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ry(y_max_r):.1f}" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.1f}</text>')
    for yt in [0.0, 0.4, 0.8, 1.0, 1.4]:
        gy = ry(yt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry(y_max_r) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 14:.1f}" y="{ry0 + 4:.1f}" font-size="12" fill="#334155">t(s)</text>')
    parts.append(f'  <text x="{rx0 - 4:.1f}" y="{ry(y_max_r) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">theta(t)</text>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry(1.0):.1f}" x2="{rx0 + rw:.1f}" y2="{ry(1.0):.1f}" stroke="#475569" stroke-width="1.2" stroke-dasharray="5,4"/>')

    ts_c = np.arange(0.0, t_max_r + dt, dt)

    def sim_cascade(kv: float, kp_out: float) -> np.ndarray:
        # 位置外环 kp_out 生成期望速度 v_d, 速度内环 kv 驱动 J=0.05 (带宽 omega_v = kv/J)
        th, w = 0.0, 0.0
        out = []
        for _ in ts_c:
            out.append(th)
            w_d = kp_out * (1.0 - th)
            tau = kv * (w_d - w)
            dw = tau / 0.05
            w += dw * dt
            th += w * dt
        return np.array(out)

    # J=0.05 -> omega_v = 50 rad/s (kv=2.5), 外环 kp_out = 5.0 (10x 分离) vs kp_out = 33.0 (1.5x 耦合振荡)
    th_good = sim_cascade(2.5, 5.0)
    th_coupled = sim_cascade(2.5, 33.0)
    parts.append(f'  <polyline points="{_polyline(ts_c, th_coupled, rx, ry, y_min_r, y_max_r)}" fill="none" stroke="#d97706" stroke-width="2.3"/>')
    parts.append(f'  <polyline points="{_polyline(ts_c, th_good, rx, ry, y_min_r, y_max_r)}" fill="none" stroke="#2563eb" stroke-width="2.5"/>')

    parts.append('  <rect x="662" y="218" width="198" height="58" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('  <line x1="672" y1="238" x2="692" y2="238" stroke="#2563eb" stroke-width="2.5"/>')
    parts.append('  <text x="698" y="242" font-size="12" fill="#1d4ed8">内/外环带宽 = 10:1 (无超调)</text>')
    parts.append('  <line x1="672" y1="258" x2="692" y2="258" stroke="#d97706" stroke-width="2.3"/>')
    parts.append('  <text x="698" y="262" font-size="12" fill="#b45309">内/外环带宽 = 1.5:1 (耦合振荡)</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">测量微分防阶跃冲击；饱和瞬间用 kb*(u_sat - u_raw) 泄放积分</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">串级调参必须先内环再外环，保持内环带宽高于外环 5~10 倍</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">测量微分与反计算抗饱和守护单环；内外环 5~10× 带宽分离保障串级无耦合振荡</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. pdg_vs_ctc_tracking.svg
# ---------------------------------------------------------------------------
def _dyn_2r(q: np.ndarray, dq: np.ndarray):
    L1, L2, m1, m2, g = 0.5, 0.4, 2.0, 1.0, 9.81
    lc1, lc2 = 0.25, 0.20
    a = m1 * L1**2 / 12 + m2 * L2**2 / 12 + m1 * lc1**2 + m2 * (L1**2 + lc2**2)
    b = m2 * L1 * lc2
    d = m2 * L2**2 / 12 + m2 * lc2**2
    c2, s2 = math.cos(float(q[1])), math.sin(float(q[1]))
    M = np.array([[a + 2 * b * c2, d + b * c2], [d + b * c2, d]])
    C = np.array([[-b * s2 * float(dq[1]), -b * s2 * float(dq[0] + dq[1])], [b * s2 * float(dq[0]), 0.0]])
    G = np.array([(m1 * lc1 + m2 * L1) * g * math.cos(float(q[0])) + m2 * g * lc2 * math.cos(float(q[0] + q[1])),
                  m2 * g * lc2 * math.cos(float(q[0] + q[1]))])
    return M, C, G


def build_pdg_vs_ctc_tracking_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 2R 机械臂跟踪 q1(t)：纯 PD / PD+G / CTC 对比</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. CTC 误差相图 (e1, de1/dt)：精确模型 vs 惯量失配</text>')

    lx0, ly0, lw, lh = 64.0, 326.0, 344.0, 236.0
    t_max, y_min, y_max = 2.4, -0.62, 0.72
    lx = lambda v: lx0 + (v / t_max) * lw
    ly = lambda v: ly0 - ((v - y_min) / (y_max - y_min)) * lh

    for xt in [0.0, 0.6, 1.2, 1.8, 2.4]:
        gx = lx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly(y_max):.1f}" x2="{gx:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ly0 + 16:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.1f}</text>')
    for yt in [-0.5, -0.2, 0.0, 0.2, 0.4, 0.6]:
        gy = ly(yt)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 12:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly(y_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 + lw + 14:.1f}" y="{ly0 + 4:.1f}" font-size="12" fill="#334155">t(s)</text>')
    parts.append(f'  <text x="{lx0 - 4:.1f}" y="{ly(y_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">q1(rad)</text>')

    dt = 0.002
    ts = np.arange(0.0, t_max + dt, dt)

    def sim_2r(mode: str, mass_scale: float = 1.0):
        q = np.array([0.12, math.pi / 2.0])
        dq = np.zeros(2)
        q1_log, e1_log, de1_log = [], [], []
        for t in ts:
            qd = np.array([0.4 * math.sin(3.0 * t), math.pi / 2.0])
            dqd = np.array([1.2 * math.cos(3.0 * t), 0.0])
            ddqd = np.array([-3.6 * math.sin(3.0 * t), 0.0])
            e = qd - q
            de = dqd - dq
            M, C, G = _dyn_2r(q, dq)
            if mode == "pd":
                tau = 35.0 * e + 8.0 * de
            elif mode == "pdg":
                tau = 35.0 * e + 8.0 * de + G
            else:  # ctc
                u = ddqd + 64.0 * e + 16.0 * de
                M_hat = M * mass_scale
                h_hat = (C @ dq + G) * mass_scale
                tau = M_hat @ u + h_hat
            ddq = np.linalg.solve(M, tau - C @ dq - G)
            q1_log.append(q[0])
            e1_log.append(e[0])
            de1_log.append(de[0])
            dq += ddq * dt
            q += dq * dt
        return np.array(q1_log), np.array(e1_log), np.array(de1_log)

    qd_ref = 0.4 * np.sin(3.0 * ts)
    q_pd, _, _ = sim_2r("pd")
    q_pdg, _, _ = sim_2r("pdg")
    q_ctc, e_exact, de_exact = sim_2r("ctc", 1.0)
    _, e_mis, de_mis = sim_2r("ctc", 0.88)

    parts.append(f'  <polyline points="{_polyline(ts, q_pd, lx, ly, y_min, y_max)}" fill="none" stroke="#dc2626" stroke-width="2.1"/>')
    parts.append(f'  <polyline points="{_polyline(ts, q_pdg, lx, ly, y_min, y_max)}" fill="none" stroke="#d97706" stroke-width="2.1" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_polyline(ts, q_ctc, lx, ly, y_min, y_max)}" fill="none" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append(f'  <polyline points="{_polyline(ts, qd_ref, lx, ly, y_min, y_max)}" fill="none" stroke="#1e293b" stroke-width="1.4" stroke-dasharray="3,3"/>')

    parts.append('  <rect x="206" y="72" width="198" height="62" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('  <line x1="214" y1="87" x2="234" y2="87" stroke="#1e293b" stroke-width="1.4" stroke-dasharray="3,3"/>')
    parts.append('  <text x="240" y="91" font-size="12" fill="#334155">参考 qd(t) / 精确 CTC 重合</text>')
    parts.append('  <line x1="214" y1="105" x2="234" y2="105" stroke="#d97706" stroke-width="2.1" stroke-dasharray="6,3"/>')
    parts.append('  <text x="240" y="109" font-size="12" fill="#b45309">PD+G: 消重力垂坠但有滞后</text>')
    parts.append('  <line x1="214" y1="123" x2="234" y2="123" stroke="#dc2626" stroke-width="2.1"/>')
    parts.append('  <text x="240" y="127" font-size="12" fill="#b91c1c">纯 PD: 重力静差明显偏移</text>')

    # --- 右面板：相平面 (e1, de1/dt) ---
    rx0, ry0, rw, rh = 522.0, 326.0, 344.0, 236.0
    ex_min, ex_max, dey_min, dey_max = -0.15, 0.12, -1.4, 1.5
    rx = lambda v: rx0 + ((v - ex_min) / (ex_max - ex_min)) * rw
    ry = lambda v: ry0 - ((v - dey_min) / (dey_max - dey_min)) * rh

    for xt in [-0.12, -0.06, 0.0, 0.06, 0.12]:
        gx = rx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ry(dey_max):.1f}" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 16:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.2f}</text>')
    for yt in [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]:
        gy = ry(yt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{rx(0.0):.1f}" y1="{ry(dey_max):.1f}" x2="{rx(0.0):.1f}" y2="{ry0:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry(0.0):.1f}" x2="{rx0 + rw:.1f}" y2="{ry(0.0):.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry(dey_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 14:.1f}" y="{ry0 + 4:.1f}" font-size="12" fill="#334155">e1</text>')
    parts.append(f'  <text x="{rx0 + 4:.1f}" y="{ry(dey_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">de1/dt</text>')

    pts_ex = " ".join(f"{rx(float(a)):.1f},{ry(float(b)):.1f}" for a, b in zip(e_exact, de_exact))
    pts_mis = " ".join(f"{rx(float(np.clip(a, ex_min, ex_max))):.1f},{ry(float(np.clip(b, dey_min, dey_max))):.1f}" for a, b in zip(e_mis, de_mis))
    parts.append(f'  <polyline points="{pts_mis}" fill="none" stroke="#dc2626" stroke-width="2.1"/>')
    parts.append(f'  <polyline points="{pts_ex}" fill="none" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append(f'  <circle cx="{rx(float(e_exact[0])):.1f}" cy="{ry(float(de_exact[0])):.1f}" r="4" fill="#1e293b"/>')
    parts.append(f'  <circle cx="{rx(0.0):.1f}" cy="{ry(0.0):.1f}" r="4.5" fill="#0d9488"/>')

    parts.append('  <rect x="534" y="254" width="212" height="50" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append('  <line x1="542" y1="271" x2="564" y2="271" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append('  <text x="570" y="275" font-size="12" fill="#0f766e">精确 M,h: 指数收敛至原点 (0,0)</text>')
    parts.append('  <line x1="542" y1="291" x2="564" y2="291" stroke="#dc2626" stroke-width="2.1"/>')
    parts.append('  <text x="570" y="295" font-size="12" fill="#b91c1c">惯量/重力 -12%: 残留闭合极限环</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">PD+G 用位置能量消除稳态垂坠；CTC 将反馈也乘 M(q) 实现线性解耦</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">模型误差 ΔM, Δh 在 CTC 闭环右侧注入等价外扰并残留追踪环</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">PD+G 靠重力能量消除稳态垂坠；CTC 以全状态反馈线性化实现解耦，失配时退化为外扰残差</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4. osc_dynamic_nullspace.svg
# ---------------------------------------------------------------------------
def build_osc_dynamic_nullspace_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 直角 2R 仅 X 任务零空间：几何逆 vs 动态一致逆</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 构型 q=[0,90°] 操作空间惯量椭圆 Lambda(q)</text>')

    # 左面板：固定基座 2R 直角构型 (0, 90°), J_x = [-0.4, -0.4], M^-1=[[2.4,-2.4],[-2.4,21.15]]
    # 画 2R 臂示意图 + 矢量加速度比对柱状/方向对比
    ox, oy = 148.0, 260.0
    sc = 210.0  # 1m -> 210px -> l1=105px, l2=84px
    p0 = (ox, oy)
    p1 = (ox + 0.5 * sc, oy)
    p2 = (ox + 0.5 * sc, oy - 0.4 * sc)

    parts.append(f'  <line x1="{ox - 20:.1f}" y1="{oy + 28:.1f}" x2="{ox + 150:.1f}" y2="{oy + 28:.1f}" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(f'  <line x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" stroke="#334155" stroke-width="7" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#0d9488" stroke-width="6" stroke-linecap="round"/>')
    parts.append(f'  <circle cx="{p0[0]:.1f}" cy="{p0[1]:.1f}" r="6" fill="#0f172a"/>')
    parts.append(f'  <circle cx="{p1[0]:.1f}" cy="{p1[1]:.1f}" r="5" fill="#0f172a"/>')
    parts.append(f'  <circle cx="{p2[0]:.1f}" cy="{p2[1]:.1f}" r="5" fill="#2563eb"/>')
    parts.append(f'  <text x="{0.5*(p0[0]+p1[0]):.1f}" y="{oy+18:.1f}" text-anchor="middle" font-size="12" fill="#334155">L1=0.5m, 2kg</text>')
    parts.append(f'  <text x="{p1[0]+34:.1f}" y="{0.5*(p1[1]+p2[1]):.1f}" font-size="12" fill="#0f766e">L2=0.4m, 1kg</text>')

    # 几何零空间造成 ddx = +3.75 m/s^2 向右泄漏箭头 vs 动态一致逆 ddx = 0
    parts.append(f'  <line x1="{p2[0]:.1f}" y1="{p2[1]-8:.1f}" x2="{p2[0]+105:.1f}" y2="{p2[1]-8:.1f}" stroke="#dc2626" stroke-width="2.6" marker-end="url(#arrow-red)"/>')
    parts.append(f'  <rect x="262" y="128" width="146" height="36" rx="5" fill="#fef2f2" stroke="#fca5a5"/>')
    parts.append('  <text x="335" y="144" text-anchor="middle" font-size="12" font-weight="600" fill="#b91c1c">几何投影 Nk^T tau0</text>')
    parts.append('  <text x="335" y="159" text-anchor="middle" font-size="12" fill="#b91c1c">X 加速度泄漏 3.75 m/s²!</text>')

    parts.append('  <rect x="46" y="74" width="194" height="72" rx="6" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append('  <text x="56" y="94" font-size="12" font-weight="700" fill="#0f172a">动态一致逆 J_bar = M^-1 J^T Lambda</text>')
    parts.append('  <text x="56" y="113" font-size="12" fill="#0f766e">N_dyn^T tau0 = [1, 0]^T</text>')
    parts.append('  <text x="56" y="132" font-size="12" font-weight="700" fill="#0f766e">J_x M^-1 N_dyn^T tau0 = 0 (零泄漏)</text>')

    # 右面板：Lambda = diag(1/3, 5/3) 方向惯量椭圆 & Lambda^{-1} = diag(3, 0.6) 单位力加速度椭圆
    cx, cy = 680.0, 215.0
    parts.append(f'  <line x1="530" y1="{cy:.1f}" x2="836" y2="{cy:.1f}" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="342" x2="{cx:.1f}" y2="72" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append('  <text x="842" y="219" font-size="12" fill="#334155">X</text>')
    parts.append('  <text x="684" y="68" font-size="12" fill="#334155">Y</text>')

    # Lambda = diag(0.333, 1.667): 竖直 Y 更重 (ry = 110px), 水平 X 更轻 (rx = 22px * 2 = 44px vs 110px)
    # 按平方根质量或直接比例绘制：Lambda_y=1.667 -> ry=105, Lambda_x=0.333 -> rx=47 (sqrt ratio 2.23x) 或直接对比 A=JM^-1J^T=diag(3.0, 0.6)
    parts.append(f'  <ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="126" ry="42" fill="#dbeafe" fill-opacity="0.45" stroke="#2563eb" stroke-width="2.2"/>')
    parts.append(f'  <ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="40" ry="105" fill="#ccfbf1" fill-opacity="0.40" stroke="#0d9488" stroke-width="2.2" stroke-dasharray="6,3"/>')

    parts.append('  <rect x="512" y="76" width="142" height="44" rx="5" fill="#ffffff" fill-opacity="0.93" stroke="#93c5fd"/>')
    parts.append('  <text x="583" y="94" text-anchor="middle" font-size="12" font-weight="600" fill="#1d4ed8">单位力加速度 JM^-1J^T</text>')
    parts.append('  <text x="583" y="111" text-anchor="middle" font-size="12" fill="#1d4ed8">ax=3.0, ay=0.6 m/s²/N</text>')

    parts.append('  <rect x="708" y="294" width="152" height="44" rx="5" fill="#ffffff" fill-opacity="0.93" stroke="#5eead4"/>')
    parts.append('  <text x="784" y="312" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">操作空间惯量 Lambda(q)</text>')
    parts.append('  <text x="784" y="329" text-anchor="middle" font-size="12" fill="#0f766e">Mx=0.33 kg, My=1.67 kg</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">力矩通过 M^-1 产生加速度，仅满足 JM^-1 N^T = 0 才隔离次任务</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">Y 轴靠肩臂直接顶住惯量大 (1.67kg)，X 轴靠轻腕挥动惯量小 (0.33kg)</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">仅动态一致投影满足 J M⁻¹ Nᵀ = 0，彻底阻断次任务向主任务方向的惯量加速度泄漏</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 5. impedance_admittance_hybrid.svg
# ---------------------------------------------------------------------------
def build_impedance_admittance_hybrid_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 接触高刚度墙 (Ke=10000 N/m)：导纳离散积分对比</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 力位混控正交分解 (Sv+Sf=I) 与惯量耦合提示</text>')

    # 左面板：固定参考接触刚度 Ke=10000, Md=2, Dd=40, Kd=200 (zeta_c=0.14 欠阻尼振荡 vs 高内环延迟发散)
    lx0, ly0, lw, lh = 64.0, 326.0, 344.0, 236.0
    t_max, y_min, y_max = 0.6, -2.5, 29.5
    lx = lambda v: lx0 + (v / t_max) * lw
    ly = lambda v: ly0 - ((v - y_min) / (y_max - y_min)) * lh

    for xt in [0.0, 0.15, 0.30, 0.45, 0.60]:
        gx = lx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly(y_max):.1f}" x2="{gx:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ly0 + 16:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.2f}</text>')
    for yt in [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]:
        gy = ly(yt)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.0f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 12:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly(y_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 + lw + 14:.1f}" y="{ly0 + 4:.1f}" font-size="12" fill="#334155">t(s)</text>')
    parts.append(f'  <text x="{lx0 - 4:.1f}" y="{ly(y_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">F_contact(N)</text>')

    dt = 0.001
    ts = np.arange(0.0, t_max + dt, dt)
    # 墙在 x=0, 期望压入 x_r=0.05m -> 平衡 x_eq=0.00098m, 稳态接触推力 F_wall = 10000*x ≈ 9.8 N
    def sim_contact(delay_steps: int):
        x, v = 0.0, 0.0
        buf = [0.0] * max(1, delay_steps + 1)
        forces = []
        for _ in ts:
            x_act = buf[0]
            F_wall = max(0.0, 10000.0 * x_act)
            forces.append(F_wall)
            a = (200.0 * (0.05 - x) - 40.0 * v - F_wall) / 2.0
            v += a * dt
            x += v * dt
            buf.append(x)
            buf.pop(0)
        return np.array(forces)

    f_ideal = sim_contact(0)    # 连续/无延迟 zeta_c ≈ 0.14 欠阻尼衰减至 9.8 N
    f_delay = sim_contact(6)    # 6ms 延迟相位滞后触发反复离壁弹跳

    parts.append(f'  <polyline points="{_polyline(ts, f_delay, lx, ly, y_min, y_max, clip=True)}" fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="4,3"/>')
    parts.append(f'  <polyline points="{_polyline(ts, f_ideal, lx, ly, y_min, y_max)}" fill="none" stroke="#0d9488" stroke-width="2.4"/>')

    parts.append('  <rect x="200" y="72" width="206" height="54" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    parts.append('  <line x1="210" y1="90" x2="230" y2="90" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append('  <text x="236" y="94" font-size="12" fill="#0f766e">无延迟导纳: zeta_c≈0.14 衰减收敛</text>')
    parts.append('  <line x1="210" y1="110" x2="230" y2="110" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="4,3"/>')
    parts.append('  <text x="236" y="114" font-size="12" fill="#b91c1c">6ms 延迟 + 刚墙: 离壁反复弹跳</text>')

    # 右面板：打磨曲面法向 n / 切向 t + 正交选择矩阵 Sv, Sf + Lambda 动力学耦合示意图
    # 画一条微弧形工件表面
    surf_x = np.linspace(485, 835, 60)
    surf_y = 265 - 26 * np.sin((surf_x - 485) / 350 * math.pi)
    pts_surf = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(surf_x, surf_y))
    parts.append(f'  <polyline points="{pts_surf}" fill="none" stroke="#334155" stroke-width="4.0"/>')
    parts.append('  <path d="M 485 265 Q 660 213 835 265 L 835 320 L 485 320 Z" fill="#e2e8f0" fill-opacity="0.55"/>')
    parts.append('  <text x="680" y="302" text-anchor="middle" font-size="12" font-weight="600" fill="#475569">未知或刚性环境表面 (n_o = -n)</text>')

    cx, cy = 680.0, 239.0
    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="#2563eb"/>')
    # 切向箭头 t (位置/速度控制 Sv)
    parts.append(f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + 125:.1f}" y2="{cy:.1f}" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <text x="{cx + 132:.1f}" y="{cy + 4:.1f}" font-size="12" font-weight="700" fill="#1d4ed8">t (切向)</text>')
    # 法向箭头 n (外法向力控制 Sf) — 放在两框中间，标签放箭头右侧清晰处
    parts.append(f'  <line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx:.1f}" y2="{cy - 86:.1f}" stroke="#dc2626" stroke-width="2.6" marker-end="url(#arrow-red)"/>')
    parts.append(f'  <text x="{cx + 8:.1f}" y="{cy - 76:.1f}" font-size="12" font-weight="700" fill="#b91c1c">n (法向)</text>')

    # 卡片说明正交与动力学耦合（收窄并抬高避开 n 箭头）
    parts.append('  <rect x="484" y="64" width="178" height="68" rx="6" fill="#ffffff" stroke="#fca5a5"/>')
    parts.append('  <text x="573" y="83" text-anchor="middle" font-size="12" font-weight="700" fill="#b91c1c">法向力控制子空间</text>')
    parts.append('  <text x="573" y="101" text-anchor="middle" font-size="12" fill="#334155">Sf=nnᵀ, f=fd+Kp·ef</text>')
    parts.append('  <text x="573" y="119" text-anchor="middle" font-size="12" fill="#64748b">法向不可用固定位置弹簧</text>')

    parts.append('  <rect x="712" y="64" width="166" height="68" rx="6" fill="#ffffff" stroke="#93c5fd"/>')
    parts.append('  <text x="795" y="83" text-anchor="middle" font-size="12" font-weight="700" fill="#1d4ed8">切向位置子空间</text>')
    parts.append('  <text x="795" y="101" text-anchor="middle" font-size="12" fill="#334155">Sv = I - n n^T,  Sv*Sf = 0</text>')
    parts.append('  <text x="795" y="119" text-anchor="middle" font-size="12" fill="#64748b">几何正交但经 Lambda^-1 仍耦合</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">阻抗输出力矩、导纳输出位姿增量；环境刚度 Ke 骤增会大幅压低阻尼比</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">Sv + Sf = I 几何分解，最终仍需 OSC 惯量或加速度层统一解耦</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">阻抗输出力矩、导纳输出位姿；力位混控几何正交后仍需惯量矩阵完成动力学解耦</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 6. vmc_grasp_friction_cone.svg
# ---------------------------------------------------------------------------
def build_vmc_grasp_friction_cone_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 四足机身 6D VMC：虚拟弹簧-阻尼与重力前馈</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 三维库仑摩擦锥 vs 四面内接金字塔线化近似</text>')

    # 左面板：四足侧面机身 VMC 原理图 + 对角小跑支撑权重转换示意
    # 机身倾斜矩形框
    parts.append('  <g transform="translate(220,175) rotate(-8)">')
    parts.append('    <rect x="-110" y="-22" width="220" height="44" rx="8" fill="#dbeafe" stroke="#2563eb" stroke-width="2.2"/>')
    parts.append('    <circle cx="-18" cy="0" r="5" fill="#0f172a"/>')
    parts.append('  </g>')
    parts.append('  <text x="236" y="177" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">CoM</text>')
    # 前后腿支柱与足端接触力 f1, f2
    parts.append('  <line x1="125" y1="204" x2="108" y2="295" stroke="#475569" stroke-width="4.5" stroke-linecap="round"/>')
    parts.append('  <line x1="312" y1="180" x2="328" y2="295" stroke="#475569" stroke-width="4.5" stroke-linecap="round"/>')
    parts.append('  <line x1="60" y1="295" x2="380" y2="295" stroke="#334155" stroke-width="2.5"/>')

    # 力臂 p_i 与地面反力 f_i
    parts.append('  <line x1="108" y1="295" x2="122" y2="230" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="36" y="254" font-size="12" font-weight="700" fill="#0f766e">f_R (w=1.0)</text>')
    parts.append('  <line x1="328" y1="295" x2="342" y2="230" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="352" y="254" font-size="12" font-weight="700" fill="#0f766e">f_F</text>')

    # 期望合力 F_d + mg 与虚拟扭矩 tau_d
    parts.append('  <line x1="202" y1="175" x2="202" y2="92" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append('  <rect x="228" y="88" width="160" height="36" rx="5" fill="#ffffff" stroke="#93c5fd"/>')
    parts.append('  <text x="308" y="103" text-anchor="middle" font-size="12" font-weight="700" fill="#1d4ed8">F_d = Kp*e_p + Kd*e_v + mg</text>')
    parts.append('  <text x="308" y="118" text-anchor="middle" font-size="12" fill="#475569">tau_d = K_R*e_R + K_w*e_w</text>')

    # 支撑权重公式标注卡
    parts.append('  <rect x="44" y="314" width="356" height="48" rx="6" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append('  <text x="230" y="333" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">Grasp 加权最小范数: F = W^-1 G^T (G W^-1 G^T + D)^-1 w_des</text>')
    parts.append('  <text x="230" y="351" text-anchor="middle" font-size="12" fill="#64748b">支撑权重 w_i 小 -&gt; 代价 1/w_i 大 -&gt; 摆动腿自动卸荷</text>')

    # 右面板：3D 圆形摩擦锥截面的 XY 俯视图（mu*fz = 60N -> 圆半径 R=60N）vs 内接菱形 |fx|+|fy|<=mu*fz vs 轴向方形
    cx, cy, R_cone = 660.0, 212.0, 102.0
    parts.append(f'  <line x1="508" y1="{cy:.1f}" x2="816" y2="{cy:.1f}" stroke="#475569" stroke-width="1.3" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="336" x2="{cx:.1f}" y2="78" stroke="#475569" stroke-width="1.3" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="822" y="{cy + 4:.1f}" font-size="12" fill="#334155">f_x</text>')
    parts.append(f'  <text x="{cx + 6:.1f}" y="76" font-size="12" fill="#334155">f_y</text>')

    # 外切方框 (独立轴约束 |fx|<=mu*fz, |fy|<=mu*fz — 对角会超出 sqrt(2)*mu*fz!)
    parts.append(f'  <rect x="{cx - R_cone:.1f}" y="{cy - R_cone:.1f}" width="{2 * R_cone:.1f}" height="{2 * R_cone:.1f}" fill="none" stroke="#d97706" stroke-width="1.8" stroke-dasharray="5,4"/>')
    # 真实圆形摩擦锥 sqrt(fx^2+fy^2) <= mu*fz
    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R_cone:.1f}" fill="#dbeafe" fill-opacity="0.45" stroke="#2563eb" stroke-width="2.4"/>')
    # 内接菱形 |fx|+|fy| <= mu*fz (WBC 4条线性保守近似)
    diamond = f"{cx:.1f},{cy - R_cone:.1f} {cx + R_cone:.1f},{cy:.1f} {cx:.1f},{cy + R_cone:.1f} {cx - R_cone:.1f},{cy:.1f}"
    parts.append(f'  <polygon points="{diamond}" fill="#ccfbf1" fill-opacity="0.55" stroke="#0d9488" stroke-width="2.3"/>')

    # 无约束原始力与径向投影点
    raw_px, raw_py = cx + 115.0, cy - 82.0
    norm_r = math.hypot(115.0, 82.0)
    proj_px = cx + 115.0 * (R_cone / norm_r)
    proj_py = cy - 82.0 * (R_cone / norm_r)
    parts.append(f'  <line x1="{raw_px:.1f}" y1="{raw_py:.1f}" x2="{proj_px:.1f}" y2="{proj_py:.1f}" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="3,2" marker-end="url(#arrow-red)"/>')
    parts.append(f'  <circle cx="{raw_px:.1f}" cy="{raw_py:.1f}" r="4.5" fill="#dc2626"/>')
    parts.append(f'  <circle cx="{proj_px:.1f}" cy="{proj_py:.1f}" r="4.5" fill="#0d9488"/>')
    parts.append(f'  <text x="{raw_px + 6:.1f}" y="{raw_py - 4:.1f}" font-size="12" font-weight="600" fill="#b91c1c">原始 f_raw</text>')
    parts.append(f'  <rect x="{proj_px - 56:.1f}" y="{proj_py - 28:.1f}" width="52" height="17" rx="3" fill="#ffffff" fill-opacity="0.92"/>')
    parts.append(f'  <text x="{proj_px - 30:.1f}" y="{proj_py - 16:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">圆锥投影</text>')

    parts.append('  <rect x="672" y="294" width="198" height="62" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    parts.append('  <line x1="682" y1="310" x2="702" y2="310" stroke="#2563eb" stroke-width="2.4"/>')
    parts.append('  <text x="708" y="314" font-size="12" fill="#1d4ed8">精确圆锥: sqrt(fx²+fy²) ≤ mu*fz</text>')
    parts.append('  <line x1="682" y1="328" x2="702" y2="328" stroke="#0d9488" stroke-width="2.3"/>')
    parts.append('  <text x="708" y="332" font-size="12" fill="#0f766e">保守内接菱形: |fx|+|fy| ≤ mu*fz</text>')
    parts.append('  <line x1="682" y1="346" x2="702" y2="346" stroke="#d97706" stroke-width="1.8" stroke-dasharray="5,4"/>')
    parts.append('  <text x="708" y="350" font-size="12" fill="#b45309">独立方框: 对角线超界 sqrt(2) 倍</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">Grasp 将 3n 足力合成为 6D wrench，单腿靠闭链 Jacobian 映射</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">后处理投影不重求优化会引入 GF ≠ w_des 残差；QP 内置金字塔无残差</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Grasp 矩阵合成六维虚拟力旋量；QP 内置金字塔摩擦锥比后处理截断严格消除力残差</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "error_dynamics_and_msd_pid.svg": build_error_dynamics_and_msd_pid_svg,
        "digital_pid_antiwindup_cascade.svg": build_digital_pid_antiwindup_cascade_svg,
        "pdg_vs_ctc_tracking.svg": build_pdg_vs_ctc_tracking_svg,
        "osc_dynamic_nullspace.svg": build_osc_dynamic_nullspace_svg,
        "impedance_admittance_hybrid.svg": build_impedance_admittance_hybrid_svg,
        "vmc_grasp_friction_cone.svg": build_vmc_grasp_friction_cone_svg,
    }
    for name, fn in builders.items():
        svg = fn()
        ET.fromstring(svg)
        out_path = FIG_DIR / name
        out_path.write_text(svg, encoding="utf-8")
        print(f"Generated {out_path.name} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
