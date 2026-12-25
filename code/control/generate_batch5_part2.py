"""生成第五批控制理论与算法矢量图（Part 2：SVG 7–11）。

输出目录: docs/assets/figures/
7.  lqr_care_dare_poles.svg          — 连续 LQR Q/R 权衡阶跃响应与离散 DARE Riccati 迭代收敛 + z 平面极点
8.  convex_mpc_receding_horizon.svg  — Convex MPC 滚动时域推进示意与三步算例无约束/有约束 ADMM 对比
9.  nmpc_multiple_shooting_rti.svg   — Multiple Shooting 缺陷收敛 vs Single Shooting 与 RTI 双阶段时间轴
10. wbc_hqp_priority_space.svg       — HQP 严格优先级零空间逐层缩减与 2R 约束 WBC 力矩硬截断算例
11. mpc_wbc_multirate_arch.svg       — 多频率异步控制线程时序（KF 1kHz / MPC 100Hz / WBC 1kHz / 电机）与力矩构成
"""

from __future__ import annotations

import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.linalg import solve_continuous_are, solve_discrete_are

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


def _polyline(xs: np.ndarray, ys: np.ndarray, map_x, map_y, y_min: float, y_max: float) -> str:
    pts = []
    for xv, yv in zip(xs, ys):
        yv_c = float(np.clip(yv, y_min - 0.1 * (y_max - y_min), y_max + 0.1 * (y_max - y_min)))
        pts.append(f"{map_x(float(xv)):.1f},{map_y(yv_c):.1f}")
    return " ".join(pts)


# ---------------------------------------------------------------------------
# 7. lqr_care_dare_poles.svg
# ---------------------------------------------------------------------------
def build_lqr_care_dare_poles_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 连续 CARE 权衡: 状态权重 q / 控制权重 r 扫频</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 离散 DARE z 平面开环不稳定极点拉回单位圆</text>')

    # 左面板：双积分器 A=[[0,1],[0,0]], B=[[0],[1]], Q=diag(q, 0), R=r, x0=[1,0]^T -> x1(t) 衰减曲线
    lx0, ly0, lw, lh = 64.0, 326.0, 344.0, 236.0
    t_max, y_min, y_max = 5.0, -0.15, 1.15
    lx = lambda v: lx0 + (v / t_max) * lw
    ly = lambda v: ly0 - ((v - y_min) / (y_max - y_min)) * lh

    for xt in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        gx = lx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly(y_max):.1f}" x2="{gx:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ly0 + 16:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.0f}</text>')
    for yt in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        gy = ly(yt)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly(0.0):.1f}" x2="{lx0 + lw:.1f}" y2="{ly(0.0):.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,4"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 12:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly(y_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 + lw + 14:.1f}" y="{ly0 + 4:.1f}" font-size="12" fill="#334155">t(s)</text>')
    parts.append(f'  <text x="{lx0 - 4:.1f}" y="{ly(y_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">x1(t)</text>')

    A2 = np.array([[0.0, 1.0], [0.0, 0.0]])
    B2 = np.array([[0.0], [1.0]])
    dt = 0.01
    ts = np.arange(0.0, t_max + dt, dt)

    def sim_care(q_val: float, r_val: float) -> np.ndarray:
        P = solve_continuous_are(A2, B2, np.diag([q_val, 0.0]), np.array([[r_val]]))
        K = np.linalg.solve(np.array([[r_val]]), B2.T @ P)
        x = np.array([1.0, 0.0])
        xs = []
        for _ in ts:
            xs.append(x[0])
            x = x + ((A2 - B2 @ K) @ x) * dt
        return np.array(xs)

    y_agg = sim_care(20.0, 0.2)   # 激进重 state
    y_bal = sim_care(1.0, 1.0)    # 平衡 1:1
    y_soft = sim_care(0.2, 5.0)   # 省能量重 R

    parts.append(f'  <polyline points="{_polyline(ts, y_soft, lx, ly, y_min, y_max)}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_polyline(ts, y_bal, lx, ly, y_min, y_max)}" fill="none" stroke="#2563eb" stroke-width="2.4"/>')
    parts.append(f'  <polyline points="{_polyline(ts, y_agg, lx, ly, y_min, y_max)}" fill="none" stroke="#0d9488" stroke-width="2.4"/>')

    parts.append('  <rect x="200" y="74" width="204" height="72" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    parts.append('  <line x1="210" y1="90" x2="232" y2="90" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append('  <text x="238" y="94" font-size="12" fill="#0f766e">q/r = 100 (快收敛, 峰值 u=-10)</text>')
    parts.append('  <line x1="210" y1="110" x2="232" y2="110" stroke="#2563eb" stroke-width="2.4"/>')
    parts.append('  <text x="238" y="114" font-size="12" fill="#1d4ed8">q/r = 1 (均衡, K=[1, 1.414])</text>')
    parts.append('  <line x1="210" y1="130" x2="232" y2="130" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append('  <text x="238" y="134" font-size="12" fill="#b45309">q/r = 0.04 (慢调节, 极省力矩)</text>')

    # 右面板：离散 z 平面极点迁移（不稳定倒立摆系统 Ts=0.02s 便于清晰拉开单位圆内外半径）
    cx, cy, rad = 660.0, 212.0, 106.0
    parts.append(f'  <line x1="510" y1="{cy:.1f}" x2="845" y2="{cy:.1f}" stroke="#475569" stroke-width="1.2" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{cx:.1f}" y1="340" x2="{cx:.1f}" y2="76" stroke="#475569" stroke-width="1.2" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="850" y="{cy + 4:.1f}" font-size="12" fill="#334155">Re(z)</text>')
    parts.append(f'  <text x="{cx + 6:.1f}" y="74" font-size="12" fill="#334155">Im(z)</text>')

    # 单位圆 |z| = 1
    parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{rad:.1f}" fill="#ecfdf5" fill-opacity="0.55" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{cx - rad + 26:.1f}" y="{cy - rad + 18:.1f}" font-size="12" font-weight="600" fill="#0f766e">|z| = 1 稳定边界</text>')

    # 开环不稳定倒立摆离散极点 z = 1.32 和 0.76 (取倒立摆 Ts=0.02s 放大展示) vs DARE 闭环极点迁移
    # 标度：1.0 -> rad (106px)
    zx = lambda re: cx + re * rad
    zy = lambda im: cy - im * rad
    z_open = (1.32, 0.0)
    z_stable_open = (0.76, 0.0)
    z_closed = [(0.68, 0.24), (0.68, -0.24)]

    # 从开环极点 z=1.32 拉回单位圆内复共轭极点 0.68+-0.24j 的箭弧
    parts.append(f'  <path d="M {zx(1.32):.1f} {zy(0.0):.1f} Q {zx(1.05):.1f} {zy(0.32):.1f} {zx(0.68) + 5:.1f} {zy(0.24):.1f}" fill="none" stroke="#2563eb" stroke-width="1.9" stroke-dasharray="4,3" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <path d="M {zx(0.76):.1f} {zy(0.0):.1f} Q {zx(0.71):.1f} {zy(-0.18):.1f} {zx(0.68) + 3:.1f} {zy(-0.24):.1f}" fill="none" stroke="#2563eb" stroke-width="1.9" stroke-dasharray="4,3" marker-end="url(#arrow-blue)"/>')

    # 画开环 X 与闭环圆点
    for re, im in [z_open, z_stable_open]:
        px, py = zx(re), zy(im)
        parts.append(f'  <line x1="{px - 5:.1f}" y1="{py - 5:.1f}" x2="{px + 5:.1f}" y2="{py + 5:.1f}" stroke="#dc2626" stroke-width="2.4"/>')
        parts.append(f'  <line x1="{px - 5:.1f}" y1="{py + 5:.1f}" x2="{px + 5:.1f}" y2="{py - 5:.1f}" stroke="#dc2626" stroke-width="2.4"/>')
    parts.append(f'  <text x="{zx(1.32) + 4:.1f}" y="{zy(0.0) - 22:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#b91c1c">开环 |z|&gt;1 (发散)</text>')

    for re, im in z_closed:
        parts.append(f'  <circle cx="{zx(re):.1f}" cy="{zy(im):.1f}" r="5.0" fill="#2563eb" stroke="#ffffff" stroke-width="1.2"/>')
    parts.append(f'  <rect x="666" y="138" width="166" height="36" rx="5" fill="#ffffff" fill-opacity="0.93" stroke="#93c5fd"/>')
    parts.append('  <text x="749" y="153" text-anchor="middle" font-size="12" font-weight="600" fill="#1d4ed8">闭环 Ad - Bd*Kd</text>')
    parts.append('  <text x="749" y="168" text-anchor="middle" font-size="12" fill="#1d4ed8">所有特征值 |z_i| &lt; 1</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">LQR 只依赖 Q 与 R 相对比值，先按变量物理幅值平方反比无量纲化</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">轮腿 1ms 离散模型下最慢极点 0.9988 需注意非线性实机裕度</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">LQR 权衡由 Q/R 相对比值决定；连续 CARE 与离散 DARE 均将不稳定极点拉回稳定域</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 8. convex_mpc_receding_horizon.svg
# ---------------------------------------------------------------------------
def build_convex_mpc_receding_horizon_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 滚动时域执行：只下发 u_k*，下一拍重解推进</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 三步算例对照：无约束 QP vs |u_k|≤0.8 约束 ADMM</text>')

    # 左面板：滚动时域示意图 (两拍窗口对比 k=0..3 和 k=1..4)
    lx0, ly0, lw, lh = 56.0, 290.0, 352.0, 200.0
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 + lw + 6:.1f}" y="{ly0 + 4:.1f}" font-size="12" fill="#334155">步</text>')

    steps = [0, 1, 2, 3, 4]
    sx = lambda s: lx0 + 28.0 + s * 74.0
    for s in steps:
        px = sx(s)
        parts.append(f'  <line x1="{px:.1f}" y1="88" x2="{px:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{px:.1f}" y="{ly0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#475569">k+{s}</text>')

    # 窗口 1 (k=0..3)
    parts.append(f'  <rect x="{sx(0) - 10:.1f}" y="102" width="{3 * 74 + 20:.1f}" height="68" rx="7" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.5"/>')
    parts.append(f'  <text x="{sx(1.5):.1f}" y="121" text-anchor="middle" font-size="12" font-weight="700" fill="#1d4ed8">第 k 拍预测窗口 [u0*, u1*, u2*]</text>')
    # u0* 执行高亮，u1* u2* 丢弃虚框
    parts.append(f'  <rect x="{sx(0) - 6:.1f}" y="132" width="54" height="28" rx="5" fill="#2563eb"/>')
    parts.append(f'  <text x="{sx(0) + 21:.1f}" y="150" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">u0* 下发</text>')
    for idx, label in [(1, "u1* 丢弃"), (2, "u2* 丢弃")]:
        parts.append(f'  <rect x="{sx(idx) - 14:.1f}" y="132" width="56" height="28" rx="5" fill="#ffffff" stroke="#93c5fd" stroke-dasharray="3,2"/>')
        parts.append(f'  <text x="{sx(idx) + 14:.1f}" y="150" text-anchor="middle" font-size="12" fill="#64748b">{label}</text>')

    # 箭头表明真实系统演化到 x_{k+1} 后窗口右移
    parts.append(f'  <path d="M {sx(0) + 21:.1f} 162 L {sx(1) - 14:.1f} 206" fill="none" stroke="#0d9488" stroke-width="2.0" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <text x="{sx(0) + 60:.1f}" y="191" font-size="12" font-weight="600" fill="#0f766e">实测 x_k+1 反馈重解</text>')

    # 窗口 2 (k+1..k+4)
    parts.append(f'  <rect x="{sx(1) - 16:.1f}" y="206" width="{3 * 74 + 26:.1f}" height="68" rx="7" fill="#ecfdf5" stroke="#0d9488" stroke-width="1.5"/>')
    parts.append(f'  <text x="{sx(2.5):.1f}" y="225" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">第 k+1 拍新窗口 [u0_new*, ...]</text>')
    parts.append(f'  <rect x="{sx(1) - 12:.1f}" y="236" width="60" height="28" rx="5" fill="#0d9488"/>')
    parts.append(f'  <text x="{sx(1) + 18:.1f}" y="254" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">新 u0* 下发</text>')
    for idx in (2, 3):
        parts.append(f'  <rect x="{sx(idx) - 12:.1f}" y="236" width="54" height="28" rx="5" fill="#ffffff" stroke="#5eead4" stroke-dasharray="3,2"/>')
        parts.append(f'  <text x="{sx(idx) + 15:.1f}" y="254" text-anchor="middle" font-size="12" fill="#64748b">预测</text>')

    # 右面板：6.8 节三步算例真实数值 (无约束 U*=[12,11,8]/13 vs 简单截断 vs KKT约束解 [0.8, 0.8, 0.7])
    rx0, ry0, rw, rh = 522.0, 326.0, 344.0, 236.0
    k_min, k_max, u_min, u_max = -0.2, 2.5, 0.45, 1.02
    rx = lambda v: rx0 + ((v - k_min) / (k_max - k_min)) * rw
    ry = lambda v: ry0 - ((v - u_min) / (u_max - u_min)) * rh

    for kt in [0, 1, 2]:
        gx = rx(kt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ry(u_max):.1f}" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 16:.1f}" text-anchor="middle" font-size="12" fill="#475569">u{kt}</text>')
    for ut in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        gy = ry(ut)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{ut:.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry(u_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 - 4:.1f}" y="{ry(u_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">输入序列</text>')

    # u <= 0.8 红线边界与不可行影区
    parts.append(f'  <rect x="{rx0:.1f}" y="{ry(u_max):.1f}" width="{rw:.1f}" height="{ry(0.8) - ry(u_max):.1f}" fill="#fee2e2" fill-opacity="0.45"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry(0.8):.1f}" x2="{rx0 + rw:.1f}" y2="{ry(0.8):.1f}" stroke="#dc2626" stroke-width="1.9" stroke-dasharray="6,4"/>')
    parts.append(f'  <text x="{rx(2.15):.1f}" y="{ry(0.8) - 8:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#b91c1c">约束上限 |u_k| ≤ 0.8</text>')

    ks = np.array([0.0, 1.0, 2.0])
    u_free = np.array([12.0 / 13.0, 11.0 / 13.0, 8.0 / 13.0])
    u_naive = np.clip(u_free, -0.8, 0.8)
    u_kkt = np.array([0.8, 0.8, 0.7])

    parts.append(f'  <polyline points="{_polyline(ks, u_free, rx, ry, u_min, u_max)}" fill="none" stroke="#64748b" stroke-width="2.0" stroke-dasharray="4,3"/>')
    parts.append(f'  <polyline points="{_polyline(ks, u_naive, rx, ry, u_min, u_max)}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append(f'  <polyline points="{_polyline(ks, u_kkt, rx, ry, u_min, u_max)}" fill="none" stroke="#0d9488" stroke-width="2.6"/>')

    for k, uf, un, uk in zip(ks, u_free, u_naive, u_kkt):
        parts.append(f'  <circle cx="{rx(float(k)):.1f}" cy="{ry(float(uf)):.1f}" r="4.0" fill="#64748b"/>')
        parts.append(f'  <circle cx="{rx(float(k)):.1f}" cy="{ry(float(un)):.1f}" r="4.2" fill="#d97706"/>')
        parts.append(f'  <circle cx="{rx(float(k)):.1f}" cy="{ry(float(uk)):.1f}" r="4.6" fill="#0d9488"/>')

    # 在 u2 处显式标出 KKT 重分配抬升 0.615 -> 0.700
    parts.append(f'  <line x1="{rx(2.0):.1f}" y1="{ry(float(u_naive[2])):.1f}" x2="{rx(2.0):.1f}" y2="{ry(0.7):.1f}" stroke="#0d9488" stroke-width="1.6" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <rect x="{rx(2.0) - 96:.1f}" y="{ry(0.67) - 11:.1f}" width="88" height="30" rx="4" fill="#ffffff" fill-opacity="0.92"/>')
    parts.append(f'  <text x="{rx(2.0) - 10:.1f}" y="{ry(0.67):.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#0f766e">H 非对角耦合</text>')
    parts.append(f'  <text x="{rx(2.0) - 10:.1f}" y="{ry(0.67) + 14:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#0f766e">u2: 0.615→0.700</text>')

    parts.append('  <rect x="530" y="256" width="212" height="60" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    parts.append('  <line x1="538" y1="272" x2="558" y2="272" stroke="#64748b" stroke-width="2.0" stroke-dasharray="4,3"/>')
    parts.append('  <text x="564" y="276" font-size="12" fill="#475569">无约束最优 [0.923, 0.846, 0.615]</text>')
    parts.append('  <line x1="538" y1="290" x2="558" y2="290" stroke="#d97706" stroke-width="2.2" stroke-dasharray="6,3"/>')
    parts.append('  <text x="564" y="294" font-size="12" fill="#b45309">直接截断: u2 梯度非零非最优</text>')
    parts.append('  <line x1="538" y1="308" x2="558" y2="308" stroke="#0d9488" stroke-width="2.6"/>')
    parts.append('  <text x="564" y="312" font-size="12" fill="#0f766e">KKT / ADMM 精确解 [0.8, 0.8, 0.7]</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">用未来 N 步防止近视碰撞或倾倒，靠闭环重求抗预测偏差</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">H=Cp^T Q_bar Cp + R_bar 耦合各步，约束激活必须重解 QP</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Convex MPC 以滚动时域 QP 处理多步预测与硬约束，每拍仅执行 u₀* 并在下一拍重解</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 9. nmpc_multiple_shooting_rti.svg
# ---------------------------------------------------------------------------
def build_nmpc_multiple_shooting_rti_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. Multiple Shooting 缺陷间隙收敛 (iter=0 → 2)</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 实时迭代 RTI 双阶段流水线时序图</text>')

    # 左面板：分段积分出现缺陷 d_k = f(x_k, u_k) - x_{k+1}，随 SQP 轮次逐轮弥合
    lx0, ly0, lw, lh = 64.0, 326.0, 344.0, 236.0
    t_max, y_min, y_max = 3.0, 0.0, 1.35
    lx = lambda v: lx0 + (v / t_max) * lw
    ly = lambda v: ly0 - ((v - y_min) / (y_max - y_min)) * lh

    for kt in [0, 1, 2, 3]:
        gx = lx(kt)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly(y_max):.1f}" x2="{gx:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ly0 + 16:.1f}" text-anchor="middle" font-size="12" fill="#475569">t{kt}</text>')
    for yt in [0.0, 0.4, 0.8, 1.2]:
        gy = ly(yt)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 12:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly(y_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 - 4:.1f}" y="{ly(y_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">x_k</text>')

    # 迭代 0：3 段分段轨迹带有大间隙 (Red dashed)
    segs_iter0 = [
        (0.0, 0.20, 1.0, 0.56),
        (1.0, 0.42, 2.0, 0.84),
        (2.0, 0.72, 3.0, 1.12),
    ]
    for a, ya, b, yb in segs_iter0:
        parts.append(f'  <line x1="{lx(a):.1f}" y1="{ly(ya):.1f}" x2="{lx(b):.1f}" y2="{ly(yb):.1f}" stroke="#dc2626" stroke-width="2.1" stroke-dasharray="5,3"/>')
        parts.append(f'  <circle cx="{lx(a):.1f}" cy="{ly(ya):.1f}" r="4.0" fill="#dc2626"/>')
    # 画 t1 处的缺陷 d1 竖线
    parts.append(f'  <line x1="{lx(1.0):.1f}" y1="{ly(0.56):.1f}" x2="{lx(1.0):.1f}" y2="{ly(0.42):.1f}" stroke="#b91c1c" stroke-width="2.2" marker-end="url(#arrow-red)"/>')
    parts.append(f'  <rect x="{lx(1.0) + 10:.1f}" y="{ly(0.42) - 4:.1f}" width="76" height="19" rx="3" fill="#ffffff" fill-opacity="0.92"/>')
    parts.append(f'  <text x="{lx(1.0) + 14:.1f}" y="{ly(0.42) + 9:.1f}" font-size="12" font-weight="700" fill="#b91c1c">缺陷 d_k ≠ 0</text>')

    # 收敛后连续无缺陷曲线 (Teal solid)
    ts_ms = np.linspace(0.0, 3.0, 60)
    xs_conv = 0.20 + 0.31 * ts_ms + 0.015 * ts_ms**2
    parts.append(f'  <polyline points="{_polyline(ts_ms, xs_conv, lx, ly, y_min, y_max)}" fill="none" stroke="#0d9488" stroke-width="2.7"/>')
    for kt in [0.0, 1.0, 2.0, 3.0]:
        yv = 0.20 + 0.31 * kt + 0.015 * kt**2
        parts.append(f'  <circle cx="{lx(kt):.1f}" cy="{ly(yv):.1f}" r="4.2" fill="#0d9488"/>')

    parts.append('  <rect x="74" y="74" width="212" height="52" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    parts.append('  <line x1="84" y1="91" x2="106" y2="91" stroke="#dc2626" stroke-width="2.1" stroke-dasharray="5,3"/>')
    parts.append('  <text x="112" y="95" font-size="12" fill="#b91c1c">初猜分段积分: 节点存在缺陷 d_k</text>')
    parts.append('  <line x1="84" y1="111" x2="106" y2="111" stroke="#0d9488" stroke-width="2.7"/>')
    parts.append('  <text x="112" y="115" font-size="12" fill="#0f766e">SQP 弥合缺陷 (d_k → 0), 数值稳定</text>')

    # 右面板：RTI 实操两阶段时序（Prep 准备 + Feedback 反馈 < 1ms + Warm-Start Shift）
    parts.append('  <rect x="486" y="74" width="388" height="278" rx="8" fill="#ffffff" stroke="#e2e8f0"/>')
    parts.append('  <line x1="504" y1="145" x2="856" y2="145" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append('  <text x="856" y="164" text-anchor="end" font-size="12" fill="#475569">控制周期 t</text>')

    # 准备阶段 (上一拍结束后立刻并行计算线性化与 Hessian)
    parts.append('  <rect x="512" y="102" width="180" height="36" rx="5" fill="#dbeafe" stroke="#2563eb" stroke-width="1.6"/>')
    parts.append('  <text x="602" y="118" text-anchor="middle" font-size="12" font-weight="700" fill="#1d4ed8">准备阶段 Preparation</text>')
    parts.append('  <text x="602" y="132" text-anchor="middle" font-size="12" fill="#1e40af">RK2积分 + Ak,Bk + GN Hessian 稠密化</text>')

    # 新传感器到达竖线
    parts.append('  <line x1="704" y1="86" x2="704" y2="180" stroke="#dc2626" stroke-width="2.0" stroke-dasharray="4,2"/>')
    parts.append('  <text x="704" y="194" text-anchor="middle" font-size="12" font-weight="700" fill="#b91c1c">x_meas 到达</text>')

    # 反馈阶段 (< 1 ms 极短内仅代新初值解单步 QP)
    parts.append('  <rect x="706" y="102" width="66" height="36" rx="5" fill="#ccfbf1" stroke="#0d9488" stroke-width="1.8"/>')
    parts.append('  <text x="739" y="118" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">反馈解QP</text>')
    parts.append('  <text x="739" y="132" text-anchor="middle" font-size="12" fill="#0f766e">延迟&lt;1ms</text>')

    # 下发 & Warm-Start Shift 准备下一拍
    parts.append('  <rect x="778" y="102" width="68" height="36" rx="5" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>')
    parts.append('  <text x="812" y="118" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">时移热启动</text>')
    parts.append('  <text x="812" y="132" text-anchor="middle" font-size="12" fill="#92400e">下发 u0*</text>')

    # 下方摘要框：RTI 三层迭代层次对比
    parts.append('  <rect x="506" y="210" width="348" height="126" rx="6" fill="#f8fafc" stroke="#cbd5e1"/>')
    parts.append('  <text x="520" y="232" font-size="12" font-weight="700" fill="#0f172a">NMPC-SQP-RTI 实时化核心设计:</text>')
    parts.append('  <text x="520" y="253" font-size="12" fill="#334155">1. GN Hessian 替代精确二阶导: 半正定且免模型二阶张量</text>')
    parts.append('  <text x="520" y="273" font-size="12" fill="#334155">2. 每周期仅 1 轮 SQP + 轨迹右移热启动, 靠高频迭代弥合</text>')
    parts.append('  <text x="520" y="293" font-size="12" fill="#334155">3. 将重计算移出传感->执行关键路径, 极大压低相位延迟</text>')
    parts.append('  <text x="520" y="315" font-size="12" font-weight="600" fill="#0f766e">典型四足 24D 状态 (OCS2): 更新频率 50 ~ 100 Hz</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">Multiple Shooting 把整段初值敏度截断在区间内部，防止梯度爆炸</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">RTI 不等迭代彻底收敛，而是把 SQP 拆成“预Linearize + 快速解QP”</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Multiple Shooting 将非线性缺陷局部化；RTI 拆分预线性化与快解 QP 满足高频闭环时限</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 10. wbc_hqp_priority_space.svg
# ---------------------------------------------------------------------------
def build_wbc_hqp_priority_space_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. HQP 严格零空间投影 vs 加权 QP 权重妥协</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 2R 受限 WBC 算例：主次任务牺牲次任务保力矩硬界</text>')

    # 左面板：一维冲突任务 u=1 (w1), u=-1 (w2) 加权折中随 w1/w2 曲线 + 严格层级直达 u=1
    lx0, ly0, lw, lh = 64.0, 326.0, 344.0, 236.0
    log_min, log_max, u_min, u_max = 0.0, 3.0, 0.0, 1.15
    lx = lambda r: lx0 + ((math.log10(r) - log_min) / (log_max - log_min)) * lw
    ly = lambda v: ly0 - ((v - u_min) / (u_max - u_min)) * lh

    for ratio, lbl in [(1, "1:1"), (10, "10:1"), (100, "100:1"), (1000, "1000:1")]:
        gx = lx(ratio)
        parts.append(f'  <line x1="{gx:.1f}" y1="{ly(u_max):.1f}" x2="{gx:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ly0 + 16:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{lbl}</text>')
    for ut in [0.2, 0.4, 0.6, 0.8, 1.0]:
        gy = ly(ut)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{gy:.1f}" x2="{lx0 + lw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{ut:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 12:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly(u_max) - 12:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 + lw / 2:.1f}" y="{ly0 + 36:.1f}" text-anchor="middle" font-size="12" fill="#334155">权重比 w1/w2</text>')
    parts.append(f'  <text x="{lx0 - 4:.1f}" y="{ly(u_max) - 16:.1f}" text-anchor="middle" font-size="12" fill="#334155">u*</text>')

    # HQP 恒定严格保主任务 u=1.0
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly(1.0):.1f}" x2="{lx0 + lw:.1f}" y2="{ly(1.0):.1f}" stroke="#0d9488" stroke-width="2.6"/>')

    # 加权 QP u* = (r - 1)/(r + 1)
    rs = np.logspace(0.0, 3.0, 120)
    pts_w = " ".join(f"{lx(float(r)):.1f},{ly(float((r - 1.0) / (r + 1.0))):.1f}" for r in rs)
    parts.append(f'  <polyline points="{pts_w}" fill="none" stroke="#d97706" stroke-width="2.5"/>')

    # 100:1 点标出 0.9802 (1.98% 泄露误差)
    r_100, u_100 = 100.0, 99.0 / 101.0
    parts.append(f'  <circle cx="{lx(r_100):.1f}" cy="{ly(u_100):.1f}" r="4.5" fill="#dc2626"/>')
    parts.append(f'  <rect x="200" y="160" width="198" height="68" rx="6" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    parts.append('  <line x1="210" y1="177" x2="232" y2="177" stroke="#0d9488" stroke-width="2.6"/>')
    parts.append('  <text x="238" y="181" font-size="12" fill="#0f766e">HQP: 主任务严格 u1* = 1.000</text>')
    parts.append('  <line x1="210" y1="196" x2="232" y2="196" stroke="#d97706" stroke-width="2.5"/>')
    parts.append('  <text x="238" y="200" font-size="12" fill="#b45309">Weighted QP: (w1-w2)/(w1+w2)</text>')
    parts.append('  <text x="238" y="218" font-size="12" font-weight="600" fill="#b91c1c">100:1 时仍有误差 u*=0.9802</text>')

    # 右面板：2R 打磨受限 WBC (机械臂.md 12.5 节) 柱状对照：无约束 vs |tau2|<=0.2 受限 QP
    # 对比三项：法向力 lam_c (5N -> 5N 保持), 切向加速度 ax (2.0 -> 1.5 m/s^2), 关节2力矩 |tau2| (0.267 -> 0.200 Nm 截断)
    rx0, ry0, rw, rh = 522.0, 326.0, 344.0, 236.0
    cats = ["法向力 (N/5)", "切向 ax (m/s²)", "|tau2| (Nm×5)"]
    uncon_vals = [1.0, 2.0, 0.2667 * 5.0]
    con_vals = [1.0, 1.5, 0.200 * 5.0]

    v_max = 2.65
    ry = lambda v: ry0 - (v / v_max) * rh
    for yt, lbl in [(0.0, "0"), (0.5, "0.5"), (1.0, "1.0"), (1.5, "1.5"), (2.0, "2.0"), (2.5, "2.5")]:
        gy = ry(yt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0 - 7:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{lbl}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.4"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry(v_max) - 10:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + 4:.1f}" y="{ry(v_max) - 14:.1f}" font-size="12" fill="#334155">归一化幅值</text>')

    # |tau2| <= 0.2 Nm 上限线 (0.2*5 = 1.0)
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry(1.0):.1f}" x2="{rx0 + rw:.1f}" y2="{ry(1.0):.1f}" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,4"/>')

    bar_w = 36.0
    centers = [rx0 + 64, rx0 + 174, rx0 + 284]
    raw_lbls = [("5.0", "5.0"), ("2.0", "1.5"), ("0.267", "0.200")]
    for c, u_v, c_v, lbl, (lu, lc) in zip(centers, uncon_vals, con_vals, cats, raw_lbls):
        # 无约束灰/橙柱
        h1 = (u_v / v_max) * rh
        parts.append(f'  <rect x="{c - bar_w - 3:.1f}" y="{ry0 - h1:.1f}" width="{bar_w:.1f}" height="{h1:.1f}" rx="3" fill="#94a3b8"/>')
        parts.append(f'  <text x="{c - bar_w/2 - 3:.1f}" y="{ry0 - h1 - 5:.1f}" text-anchor="middle" font-size="12" fill="#475569">{lu}</text>')
        # WBC-QP 青柱
        h2 = (c_v / v_max) * rh
        parts.append(f'  <rect x="{c + 3:.1f}" y="{ry0 - h2:.1f}" width="{bar_w:.1f}" height="{h2:.1f}" rx="3" fill="#0d9488"/>')
        parts.append(f'  <text x="{c + bar_w/2 + 3:.1f}" y="{ry0 - h2 - 5:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#0f766e">{lc}</text>')
        parts.append(f'  <text x="{c:.1f}" y="{ry0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#334155">{lbl}</text>')

    parts.append(f'  <rect x="{rx0 + 12:.1f}" y="{ry(1.0) - 42:.1f}" width="106" height="20" rx="4" fill="#fef2f2" stroke="#fca5a5"/>')
    parts.append(f'  <text x="{rx0 + 65:.1f}" y="{ry(1.0) - 28:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#b91c1c">硬界 |tau2|=0.2 Nm</text>')

    parts.append('  <rect x="676" y="70" width="190" height="44" rx="5" fill="#ffffff" stroke="#cbd5e1"/>')
    parts.append('  <rect x="686" y="81" width="14" height="10" fill="#94a3b8"/>')
    parts.append('  <text x="706" y="90" font-size="12" fill="#475569">无约束逆解 (超力矩)</text>')
    parts.append('  <rect x="686" y="97" width="14" height="10" fill="#0d9488"/>')
    parts.append('  <text x="706" y="106" font-size="12" fill="#0f766e">WBC-QP 保力 5N, 降 ax</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">极端权重拉大 hessian 条件数仍会泄漏；HQP 在零空间严格隔离</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">遇硬约束激活时，WBC 主动退让低优先任务而非直接截断毁坏主任务</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">加权 QP 在极端权重下仍会泄漏且恶化条件数；HQP 在零空间严格隔离多优先级任务</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 11. mpc_wbc_multirate_arch.svg
# ---------------------------------------------------------------------------
def build_mpc_wbc_multirate_arch_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 四足异步多频率控制线程时序（0 ~ 20 ms 窗口）</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 控制谱系闭环职责与关节最终混合指令构成</text>')

    # 左面板：4 条异步线程时间轴 0..20ms
    lx0, lw = 128.0, 286.0
    tx = lambda ms: lx0 + (ms / 20.0) * lw
    rows = [
        ("状态估计 1kHz", 104.0, "#2563eb", "#dbeafe", 1.0),
        ("MPC/NMPC 100Hz", 164.0, "#7c3aed", "#ede9fe", 10.0),
        ("WBC+HQP 500Hz", 224.0, "#0d9488", "#ccfbf1", 2.0),
        ("关节 PD+FF 1kHz", 284.0, "#d97706", "#fef3c7", 1.0),
    ]
    for ms in [0, 5, 10, 15, 20]:
        px = tx(ms)
        parts.append(f'  <line x1="{px:.1f}" y1="78" x2="{px:.1f}" y2="332" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{px:.1f}" y="348" text-anchor="middle" font-size="12" fill="#64748b">{ms}ms</text>')

    for label, ry_c, stroke_c, fill_c, period in rows:
        parts.append(f'  <text x="120" y="{ry_c + 4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#334155">{label}</text>')
        parts.append(f'  <line x1="{lx0:.1f}" y1="{ry_c:.1f}" x2="{lx0 + lw:.1f}" y2="{ry_c:.1f}" stroke="#cbd5e1" stroke-width="1.5"/>')
        t = 0.0
        while t < 19.99:
            bw = 8.0 if period >= 10 else (6.0 if period >= 2 else 4.2)
            bx = tx(t)
            parts.append(f'  <rect x="{bx:.1f}" y="{ry_c - 12:.1f}" width="{bw:.1f}" height="24" rx="2.5" fill="{fill_c}" stroke="{stroke_c}" stroke-width="1.2"/>')
            t += period

    # 跨线程传递箭头 (10ms 处 MPC 输出最新轨迹，中间时段 WBC 插值保持)
    parts.append(f'  <line x1="{tx(10.0) + 4:.1f}" y1="176" x2="{tx(10.0) + 4:.1f}" y2="212" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#arrow-purple)"/>')
    parts.append(f'  <line x1="{tx(12.0) + 3:.1f}" y1="236" x2="{tx(12.0) + 3:.1f}" y2="272" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <text x="{tx(10.8):.1f}" y="198" font-size="12" font-weight="600" fill="#6d28d9">最新轨迹插值保持</text>')

    # 右面板：高层 MPC -> 中层 WBC -> 底层电机 PD+前馈 信号闭环与力矩配方图
    # 三级方框自上而下连接
    boxes = [
        (492, 72, 384, 62, "#ede9fe", "#7c3aed", "高层 NMPC / Convex MPC (50~100 Hz)",
         "规划未来质心轨迹 p_com, v_com 与接触力 f_mpc*"),
        (492, 156, 384, 68, "#ccfbf1", "#0d9488", "中层全动力学 WBC / HQP (500~1000 Hz)",
         "M·dv + h = Sᵀτ + Jcᵀf → 解出 τ_wbc, q, dq"),
        (492, 248, 384, 98, "#fef3c7", "#d97706", "底层执行器高带宽 PD + 动力学前馈 (≥1 kHz)",
         "τ_cmd = τ_wbc + Kp(q_des−q) + Kd(dq_des−dq)"),
    ]
    for x, y, w, h, fc, sc, title, desc in boxes:
        parts.append(f'  <rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fc}" stroke="{sc}" stroke-width="1.8"/>')
        parts.append(f'  <text x="{x + w/2:.1f}" y="{y + 24:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{title}</text>')
        parts.append(f'  <text x="{x + w/2:.1f}" y="{y + 45:.1f}" text-anchor="middle" font-size="12" fill="#334155">{desc}</text>')

    parts.append('  <text x="682" y="316" text-anchor="middle" font-size="12" font-weight="600" fill="#92400e">注意: 支撑腿用小 Kp/Kd 保顺应力控, 摆动腿用高 Kp/Kd 精跟踪</text>')
    parts.append('  <text x="682" y="334" text-anchor="middle" font-size="12" fill="#475569">tau_wbc 由瞬时接触与电机硬限幅保护，禁止绕过 WBC 直接强推</text>')

    parts.append('  <line x1="682" y1="134" x2="682" y2="154" stroke="#7c3aed" stroke-width="2.0" marker-end="url(#arrow-purple)"/>')
    parts.append('  <line x1="682" y1="224" x2="682" y2="246" stroke="#0d9488" stroke-width="2.0" marker-end="url(#arrow-teal)"/>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">高频 WBC 与电机环绝不能阻塞等待低频 MPC 求解器完成</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">MPC 管“未来多步不摔倒”，WBC 管“当前瞬时全约束可行力矩”</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">MPC 负责未来多步质心与接触规划，WBC 负责瞬时全约束可行力矩，高频环严禁阻塞等待</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "lqr_care_dare_poles.svg": build_lqr_care_dare_poles_svg,
        "convex_mpc_receding_horizon.svg": build_convex_mpc_receding_horizon_svg,
        "nmpc_multiple_shooting_rti.svg": build_nmpc_multiple_shooting_rti_svg,
        "wbc_hqp_priority_space.svg": build_wbc_hqp_priority_space_svg,
        "mpc_wbc_multirate_arch.svg": build_mpc_wbc_multirate_arch_svg,
    }
    for name, fn in builders.items():
        svg = fn()
        ET.fromstring(svg)
        out_path = FIG_DIR / name
        out_path.write_text(svg, encoding="utf-8")
        print(f"Generated {out_path.name} ({len(svg)} bytes)")


if __name__ == "__main__":
    main()
