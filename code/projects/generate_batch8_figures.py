"""生成第八、九批工程与个人项目定量矢量图（共 4 张 1000×420 双联图）。

输出目录: docs/assets/figures/
1. eng_motor_id_and_timing.svg       — 电机摩擦前馈最小二乘辨识与双模式多频实时调度甘特图
2. proj_bicycle_balance_and_turn.svg — 自平衡单车最小转弯半径曲线族与 Stanley yaw_ref 限幅响应
3. proj_quadruped_wbclite.svg        — 并联五杆矢状面可操作性椭圆 WBC-lite 整形与连续支撑权重插值
4. proj_wheel_leg_lqr.svg            — 六状态轮腿静态平衡兼容线 A/B/C 与 1ms 离散 LQR 闭环瞬态
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.linalg import expm, solve_discrete_are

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
        ("arrow-green", "#16a34a"),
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


def _svg_header(width: int = 1000, height: int = 420) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        f'  <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="12" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <line x1="{width // 2}" y1="22" x2="{width // 2}" y2="{height - 22}" '
        f'stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
    ]


def _polyline(xs: np.ndarray, ys: np.ndarray, map_x, map_y, y_min: float, y_max: float) -> str:
    pts = []
    span = y_max - y_min
    for xv, yv in zip(xs, ys):
        yv_c = float(np.clip(yv, y_min - 0.02 * span, y_max + 0.02 * span))
        pts.append(f"{map_x(float(xv)):.1f},{map_y(yv_c):.1f}")
    return " ".join(pts)


# ---------------------------------------------------------------------------
# 1. eng_motor_id_and_timing.svg
# ---------------------------------------------------------------------------
def build_motor_id_and_timing_svg() -> str:
    parts = _svg_header(1000, 420)
    parts.append('  <text x="250" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 电机摩擦前馈辩识与零速死区/平滑对比</text>')
    # Fix typo in title carefully before building! ("辨识")
    parts[-1] = '  <text x="250" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 电机摩擦前馈辨识与零速平滑对比</text>'
    parts.append('  <text x="750" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 嵌入式定时中断 vs 工控机多频异步调度</text>')

    # Left panel: U_ff vs velocity
    lx0, ly0, lw, lh = 72.0, 212.0, 386.0, 140.0  # origin at y=0 centered vertically
    mx_l = lambda v: lx0 + ((v + 12.0) / 24.0) * lw
    my_l = lambda u: ly0 - (u / 2.2) * lh

    for uv in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        yy = my_l(uv)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{uv:+.1f}</text>')
    for vv in [-10, -5, 0, 5, 10]:
        xx = mx_l(vv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{my_l(-2.1):.1f}" x2="{xx:.1f}" y2="{my_l(2.1):.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{my_l(-2.1)+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{vv}</text>')

    # Axes
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{mx_l(0.0):.1f}" y1="{my_l(-2.1):.1f}" x2="{mx_l(0.0):.1f}" y2="{my_l(2.1)-8:.1f}" stroke="#475569" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="{lx0+lw+4:.1f}" y="{ly0-7:.1f}" text-anchor="end" font-size="12" fill="#1e293b">角速度 v_d (rad/s)</text>')
    parts.append(f'  <text x="{mx_l(0.0)+7:.1f}" y="{my_l(2.1):.1f}" font-size="12" fill="#1e293b">稳态前馈电压 u (V)</text>')

    ks, kv = 0.42, 0.11
    vs = np.linspace(-11.5, 11.5, 240)
    us_sgn = ks * np.sign(vs) + kv * vs
    us_tanh = ks * np.tanh(vs / 0.8) + kv * vs
    # Hard sign jumps at 0: plot left and right segments cleanly
    mask_l = vs < -0.05
    mask_r = vs > 0.05
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3" points="{_polyline(vs[mask_l], us_sgn[mask_l], mx_l, my_l, -2.2, 2.2)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3" points="{_polyline(vs[mask_r], us_sgn[mask_r], mx_l, my_l, -2.2, 2.2)}"/>')
    parts.append(f'  <line x1="{mx_l(0):.1f}" y1="{my_l(-ks):.1f}" x2="{mx_l(0):.1f}" y2="{my_l(ks):.1f}" stroke="#dc2626" stroke-width="1.2" stroke-dasharray="2,2"/>')
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{_polyline(vs, us_tanh, mx_l, my_l, -2.2, 2.2)}"/>')

    # Synthetic noisy LS samples
    rng = np.random.default_rng(7)
    v_pts = np.array([-10, -8.2, -6.4, -4.5, -2.8, -1.6, 1.5, 3.0, 4.8, 6.6, 8.5, 10.2], dtype=float)
    u_pts = ks * np.sign(v_pts) + kv * v_pts + rng.normal(0.0, 0.055, size=v_pts.shape)
    for vp, up in zip(v_pts, u_pts):
        parts.append(f'  <circle cx="{mx_l(vp):.1f}" cy="{my_l(up):.1f}" r="3.2" fill="#0d9488" stroke="#ffffff" stroke-width="1"/>')

    # Annotations & legend
    parts.append('  <rect x="66" y="54" width="188" height="62" rx="6" fill="#ffffff" stroke="#e2e8f0"/>')
    parts.append('  <circle cx="80" cy="70" r="3.2" fill="#0d9488"/><text x="90" y="74" font-size="12" fill="#334155">实测稳态采样点 (QR 拟合)</text>')
    parts.append('  <line x1="73" y1="88" x2="91" y2="88" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="5,3"/><text x="96" y="92" font-size="12" fill="#b91c1c">阶跃 sgn(v) (零速震颤)</text>')
    parts.append('  <line x1="73" y1="106" x2="91" y2="106" stroke="#2563eb" stroke-width="2.5"/><text x="96" y="110" font-size="12" fill="#1d4ed8">平滑 tanh(v/ε) + kv·v</text>')
    parts.append(f'  <text x="250" y="396" text-anchor="middle" font-size="12" fill="#475569">零速附近用死区或平滑符号抑制翻转；线性区辨识 θ=[ks, kv, ka]^T 避开饱和段</text>')

    # Right panel: Multi-rate timing diagram
    rx0 = 532.0
    parts.append(f'  <text x="{rx0:.1f}" y="68" font-size="12" font-weight="700" fill="#1e3a8a">范式 A：TC264 单片机分频中断（t = 0 ~ 12 ms）</text>')
    gx0, gw = 618.0, 344.0
    mx_r1 = lambda ms: gx0 + (ms / 12.0) * gw

    for ms in [0, 2, 4, 5, 6, 8, 10, 12]:
        xx = mx_r1(ms)
        parts.append(f'  <line x1="{xx:.1f}" y1="78" x2="{xx:.1f}" y2="190" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="203" text-anchor="middle" font-size="12" fill="#64748b">{ms}ms</text>')

    # Rows A1, A2, A3
    rows_a = [
        (84, "1ms 采样", "#0d9488", [(k, 0.35) for k in range(12)]),
        (118, "5ms 平衡环", "#2563eb", [(0, 0.8), (5, 0.8), (10, 0.8)]),
        (152, "10ms 速度", "#d97706", [(0, 1.1), (10, 1.1)]),
    ]
    for ry, label, col, segs in rows_a:
        parts.append(f'  <text x="610" y="{ry+16}" text-anchor="end" font-size="12" fill="#334155">{label}</text>')
        parts.append(f'  <rect x="{gx0:.1f}" y="{ry}" width="{gw:.1f}" height="24" rx="4" fill="#f1f5f9"/>')
        for t0, dur in segs:
            x_s = mx_r1(t0)
            w_s = max(4.0, (dur / 12.0) * gw)
            parts.append(f'  <rect x="{x_s:.1f}" y="{ry+3}" width="{w_s:.1f}" height="18" rx="3" fill="{col}" opacity="0.88"/>')

    # Separator inside right panel
    parts.append('  <line x1="532" y1="224" x2="966" y2="224" stroke="#cbd5e1" stroke-width="1"/>')
    parts.append(f'  <text x="{rx0:.1f}" y="246" font-size="12" font-weight="700" fill="#1e3a8a">范式 B：NMPC + WBC 异步多线程（t = 0 ~ 15 ms）</text>')
    mx_r2 = lambda ms: gx0 + (ms / 15.0) * gw
    for ms in [0, 3, 6, 8, 9, 12, 15]:
        xx = mx_r2(ms)
        parts.append(f'  <line x1="{xx:.1f}" y1="256" x2="{xx:.1f}" y2="368" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="381" text-anchor="middle" font-size="12" fill="#64748b">{ms}ms</text>')

    rows_b = [
        (262, "100Hz MPC", "#7c3aed", [(0, 8.8), (10, 4.8)]),
        (296, "500Hz WBC", "#2563eb", [(k * 2.0, 0.75) for k in range(8)]),
        (330, "1kHz 混合环", "#16a34a", [(float(k), 0.38) for k in range(15)]),
    ]
    for ry, label, col, segs in rows_b:
        parts.append(f'  <text x="610" y="{ry+16}" text-anchor="end" font-size="12" fill="#334155">{label}</text>')
        parts.append(f'  <rect x="{gx0:.1f}" y="{ry}" width="{gw:.1f}" height="24" rx="4" fill="#f1f5f9"/>')
        for t0, dur in segs:
            x_s = mx_r2(t0)
            w_s = max(4.0, (dur / 15.0) * gw)
            parts.append(f'  <rect x="{x_s:.1f}" y="{ry+3}" width="{w_s:.1f}" height="18" rx="3" fill="{col}" opacity="0.88"/>')

    # MRT interpolation marker at t=8ms
    x_8ms = mx_r2(8.0)
    parts.append(f'  <line x1="{x_8ms:.1f}" y1="256" x2="{x_8ms:.1f}" y2="358" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="3,2"/>')
    parts.append(f'  <rect x="{x_8ms+3:.1f}" y="279" width="76" height="15" rx="3" fill="#ffffff" fill-opacity="0.92" stroke="#fca5a5" stroke-width="0.8"/>')
    parts.append(f'  <text x="{x_8ms+41:.1f}" y="290" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">α=8/15 插值</text>')
    parts.append('  <text x="750" y="399" text-anchor="middle" font-size="12" fill="#475569">控制周期不等价于闭环带宽；异步线程通过无锁策略缓存与插值解耦</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. proj_bicycle_balance_and_turn.svg
# ---------------------------------------------------------------------------
def build_bicycle_balance_and_turn_svg() -> str:
    parts = _svg_header(1000, 420)
    parts.append('  <text x="250" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 自平衡单车稳态最小转弯半径 R_min(v, θ_max)</text>')
    parts.append('  <text x="750" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 单车改造版 Stanley：yaw_ref 偏置与 ±35° 限幅</text>')

    # Left panel: R_min vs v for theta_max = 6, 10, 15, 20, 25 deg
    lx0, ly0, lw, lh = 68.0, 344.0, 392.0, 272.0
    mx_l = lambda v: lx0 + ((v - 0.8) / 1.4) * lw
    my_l = lambda r: ly0 - (r / 2.6) * lh

    for rv in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        yy = my_l(rv)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{rv:.1f}</text>')
    for vv in [1.0, 1.2, 1.5, 1.8, 2.0, 2.2]:
        xx = mx_l(vv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{vv:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0+lw+4:.1f}" y="{ly0+29:.1f}" text-anchor="end" font-size="12" fill="#1e293b">车速 v (m/s)</text>')
    parts.append(f'  <text x="{lx0+8:.1f}" y="{ly0-lh-10:.1f}" font-size="12" fill="#1e293b">最小转弯半径 R_min (m)</text>')

    g = 9.81
    vs = np.linspace(0.85, 2.15, 120)
    curves = [
        (6.0, "#dc2626", 'stroke-dasharray="5,3"', "θ_max=6° (当前限幅)"),
        (10.0, "#d97706", "", "θ_max=10°"),
        (15.0, "#2563eb", "", "θ_max=15°"),
        (20.0, "#0d9488", "", "θ_max=20°"),
        (25.0, "#7c3aed", "", "θ_max=25°"),
    ]
    for th, col, dash, _ in curves:
        rs = (vs**2) / (g * np.tan(np.deg2rad(th)))
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.2" {dash} points="{_polyline(vs, rs, mx_l, my_l, 0.0, 2.6)}"/>')

    # Reference R=1.0m line & point (v=1.2, R=1.0 => theta=8.35 deg)
    y_1m = my_l(1.0)
    parts.append(f'  <line x1="{lx0:.1f}" y1="{y_1m:.1f}" x2="{lx0+lw:.1f}" y2="{y_1m:.1f}" stroke="#64748b" stroke-width="1.2" stroke-dasharray="3,3"/>')
    parts.append(f'  <circle cx="{mx_l(1.2):.1f}" cy="{y_1m:.1f}" r="4.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.2"/>')
    parts.append(f'  <rect x="{mx_l(1.2)+7:.1f}" y="{y_1m+5:.1f}" width="154" height="17" rx="3" fill="#ffffff" fill-opacity="0.92" stroke="#fca5a5" stroke-width="0.8"/>')
    parts.append(f'  <text x="{mx_l(1.2)+11:.1f}" y="{y_1m+17:.1f}" font-size="12" font-weight="700" fill="#b91c1c">R=1m @1.2m/s 需 8.35° (&gt;6°!)</text>')

    parts.append('  <rect x="76" y="76" width="160" height="86" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#e2e8f0"/>')
    for idx, (_, col, dash, lab) in enumerate(curves):
        yy = 90 + idx * 15
        parts.append(f'  <line x1="84" y1="{yy}" x2="104" y2="{yy}" stroke="{col}" stroke-width="2.2" {dash}/>')
        parts.append(f'  <text x="110" y="{yy+3.5}" font-size="12" fill="#334155">{lab}</text>')
    parts.append('  <text x="250" y="396" text-anchor="middle" font-size="12" fill="#475569">低于 1~1.5 m/s 自稳能力骤降；高速小弯需更大侧倾与舵机裕度</text>')

    # Right panel: Stanley yaw_ref offset vs lateral error e
    rx0, ry0, rw, rh = 568.0, 210.0, 388.0, 134.0
    mx_r = lambda e: rx0 + ((e + 1.2) / 2.4) * rw
    my_r = lambda deg: ry0 - (deg / 45.0) * rh

    for deg in [-35, -20, 0, 20, 35]:
        yy = my_r(deg)
        col_g = "#fca5a5" if abs(deg) == 35 else "#e2e8f0"
        dash_g = 'stroke-dasharray="4,3"' if abs(deg) == 35 else ""
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="{col_g}" stroke-width="1.2" {dash_g}/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{deg:+}°</text>')
    for ev in [-1.0, -0.5, 0.0, 0.5, 1.0]:
        xx = mx_r(ev)
        parts.append(f'  <line x1="{xx:.1f}" y1="{my_r(-42):.1f}" x2="{xx:.1f}" y2="{my_r(42):.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{my_r(-42)+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{ev:+.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{mx_r(0):.1f}" y1="{my_r(-42):.1f}" x2="{mx_r(0):.1f}" y2="{my_r(42)-8:.1f}" stroke="#475569" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0-7:.1f}" text-anchor="end" font-size="12" fill="#1e293b">前轴横偏 e (m)</text>')
    parts.append(f'  <text x="{mx_r(0)+8:.1f}" y="{my_r(44)-4:.1f}" font-size="12" fill="#1e293b">航向修正 (°)</text>')

    es = np.linspace(-1.18, 1.18, 240)
    for v_eff, col, dash, lab in [
        (0.5, "#dc2626", "", "v=0.5 (V_FLOOR 保底)"),
        (1.5, "#2563eb", "", "v=1.5 m/s (直道基线)"),
        (2.5, "#0d9488", 'stroke-dasharray="5,3"', "v=2.5 m/s (高速柔和)"),
    ]:
        # K = 1.0, CT_SIGN = +1 (positive direction illustration)
        corr_deg = np.clip(np.rad2deg(np.arctan2(1.0 * es, v_eff)), -35.0, 35.0)
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.4" {dash} points="{_polyline(es, corr_deg, mx_r, my_r, -45.0, 45.0)}"/>')

    parts.append('  <text x="950" y="96" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">CORR_LIMIT = +35° 饱和区</text>')
    parts.append('  <text x="574" y="328" font-size="12" font-weight="700" fill="#dc2626">CORR_LIMIT = -35° 饱和区</text>')
    parts.append('  <rect x="752" y="256" width="198" height="60" rx="6" fill="#ffffff" stroke="#e2e8f0"/>')
    parts.append('  <line x1="760" y1="272" x2="780" y2="272" stroke="#dc2626" stroke-width="2.4"/><text x="786" y="276" font-size="12" fill="#334155">v≤0.5 (V_FLOOR=0.5)</text>')
    parts.append('  <line x1="760" y1="289" x2="780" y2="289" stroke="#2563eb" stroke-width="2.4"/><text x="786" y="293" font-size="12" fill="#334155">v=1.5 m/s (K=1.0)</text>')
    parts.append('  <line x1="760" y1="306" x2="780" y2="306" stroke="#0d9488" stroke-width="2.4" stroke-dasharray="5,3"/><text x="786" y="310" font-size="12" fill="#334155">v=2.5 m/s 高速衰减</text>')
    parts.append('  <text x="750" y="396" text-anchor="middle" font-size="12" fill="#475569">不直接将 δ 发给舵机；yaw_ref 低频注入转向环，严禁抢占 5ms 平衡环</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. proj_quadruped_wbclite.svg
# ---------------------------------------------------------------------------
def _five_bar_sagittal_jac(theta1: float, theta2: float) -> np.ndarray:
    l1, l2, l3, branch = 0.130, 0.160, 0.055, -1
    k_ext = (l2 + l3) / l2
    A = np.array([l1 * np.cos(theta1), l1 * np.sin(theta1)])
    C = np.array([l1 * np.cos(theta2), l1 * np.sin(theta2)])
    d = C - A
    rho = float(np.linalg.norm(d))
    m = 0.5 * (A + C)
    n = np.array([-d[1], d[0]]) / rho
    h = float(np.sqrt(l2 * l2 - 0.25 * rho * rho))
    B = m + branch * h * n
    m_b = np.vstack([B - A, B - C])
    dA_dth1 = np.array([-l1 * np.sin(theta1), l1 * np.cos(theta1)])
    dC_dth2 = np.array([-l1 * np.sin(theta2), l1 * np.cos(theta2)])
    dB_dth1 = np.linalg.solve(m_b, np.array([(B - A) @ dA_dth1, 0.0]))
    dB_dth2 = np.linalg.solve(m_b, np.array([0.0, (B - C) @ dC_dth2]))
    return np.column_stack([dA_dth1 + k_ext * (dB_dth1 - dA_dth1), k_ext * dB_dth2])


def build_quadruped_wbclite_svg() -> str:
    parts = _svg_header(1000, 420)
    parts.append('  <text x="250" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 五杆摆动矢状面可操作性椭圆与 Λ_eff 整形</text>')
    parts.append('  <text x="750" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 支撑权重 w_i 连续插值与 WBC-lite 激活区</text>')

    # Left panel: normalized manipulability & WBC-lite inverse-shaping ellipses
    cx_l, cy_l, scale = 286.0, 232.0, 110.0
    parts.append(f'  <line x1="126" y1="{cy_l}" x2="452" y2="{cy_l}" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{cx_l}" y1="362" x2="{cx_l}" y2="76" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append('  <text x="454" y="222" text-anchor="end" font-size="12" fill="#1e293b">Δx 矢状前向</text>')
    parts.append(f'  <text x="{cx_l+8}" y="88" font-size="12" fill="#1e293b">Δz 矢状竖向</text>')

    # Unit reference circle (isotropic target, r = 0.62)
    t = np.linspace(0, 2 * np.pi, 180)
    uc = np.vstack([np.cos(t), np.sin(t)])
    r_iso = 0.62 * scale
    parts.append(f'  <circle cx="{cx_l}" cy="{cy_l}" r="{r_iso:.1f}" fill="none" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,4"/>')

    # Extended config (-145, -35): J_s velocity ellipse vs Lambda_eff-shaped F = Lambda_eff * u ellipse
    js = _five_bar_sagittal_jac(np.deg2rad(-145.0), np.deg2rad(-35.0))
    gram = js @ js.T
    a_mat = gram + 1e-3 * np.trace(gram) * np.eye(2)
    lam = np.linalg.inv(a_mat)
    lam_bar = lam / np.sqrt(np.linalg.det(lam))
    lam_eff = 0.5 * np.eye(2) + 0.5 * lam_bar

    # Scale J_s so area matches reference circle roughly for visual legibility
    j_norm = js / np.sqrt(abs(np.linalg.det(js))) * 0.62
    pts_j = j_norm @ uc
    pts_poly_j = " ".join(f"{cx_l + x*scale:.1f},{cy_l - z*scale:.1f}" for x, z in zip(pts_j[0], pts_j[1]))
    parts.append(f'  <polygon points="{pts_poly_j}" fill="#2563eb" fill-opacity="0.10" stroke="#2563eb" stroke-width="2.3"/>')

    # Lambda_eff force shaping ellipse: F = Lambda_eff * f_imp (where f_imp is unit circle)
    lam_plot = lam_eff / np.sqrt(abs(np.linalg.det(lam_eff))) * 0.62
    pts_f = lam_plot @ uc
    pts_poly_f = " ".join(f"{cx_l + x*scale:.1f},{cy_l - z*scale:.1f}" for x, z in zip(pts_f[0], pts_f[1]))
    parts.append(f'  <polygon points="{pts_poly_f}" fill="#d97706" fill-opacity="0.12" stroke="#d97706" stroke-width="2.3" stroke-dasharray="6,3"/>')

    # Effective isotropic-compensated product check: sqrt(J_s J_s^T) * Lambda_eff ~ more circular
    eigvals, eigvecs = np.linalg.eigh(gram)
    sqrt_gram = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    comp = sqrt_gram @ lam_eff
    comp_plot = comp / np.sqrt(abs(np.linalg.det(comp))) * 0.62
    pts_c = comp_plot @ uc
    pts_poly_c = " ".join(f"{cx_l + x*scale:.1f},{cy_l - z*scale:.1f}" for x, z in zip(pts_c[0], pts_c[1]))
    parts.append(f'  <polygon points="{pts_poly_c}" fill="none" stroke="#16a34a" stroke-width="2.1"/>')

    parts.append('  <rect x="44" y="54" width="194" height="74" rx="6" fill="#ffffff" fill-opacity="0.95" stroke="#e2e8f0"/>')
    parts.append('  <line x1="54" y1="70" x2="74" y2="70" stroke="#2563eb" stroke-width="2.4"/><text x="80" y="74" font-size="12" fill="#1d4ed8">原始可操作椭圆 J_s (-145°,-35°)</text>')
    parts.append('  <line x1="54" y1="87" x2="74" y2="87" stroke="#d97706" stroke-width="2.4" stroke-dasharray="5,3"/><text x="80" y="91" font-size="12" fill="#b45309">整形力增益椭圆 Λ_eff</text>')
    parts.append('  <line x1="54" y1="104" x2="74" y2="104" stroke="#16a34a" stroke-width="2.1"/><text x="80" y="108" font-size="12" fill="#15803d">补偿后等效方向响应</text>')
    parts.append('  <line x1="54" y1="120" x2="74" y2="120" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="4,4"/><text x="80" y="123" font-size="12" fill="#64748b">单位归一化各向同性参考圆</text>')
    parts.append('  <text x="250" y="396" text-anchor="middle" font-size="12" fill="#475569">按 det(Λ)^(-1/2) 仅整形方向不放大总量；不纳入 θ3/y 防侧翻</text>')

    # Right panel: Stance weight interpolation
    rx0, ry0, rw, rh = 568.0, 344.0, 386.0, 272.0
    mx_r = lambda w: rx0 + w * rw
    my_kp = lambda kp: ry0 - ((kp - 550.0) / 300.0) * rh
    my_fw = lambda kfw: ry0 - (kfw / 6.0) * rh

    # Shaded WBC-lite active zone (w < 0.5)
    parts.append(f'  <rect x="{rx0:.1f}" y="{ry0-rh:.1f}" width="{0.5*rw:.1f}" height="{rh:.1f}" fill="#dbeafe" fill-opacity="0.45"/>')
    parts.append(f'  <line x1="{mx_r(0.5):.1f}" y1="{ry0:.1f}" x2="{mx_r(0.5):.1f}" y2="{ry0-rh:.1f}" stroke="#2563eb" stroke-width="1.4" stroke-dasharray="4,3"/>')
    parts.append(f'  <text x="{rx0+0.25*rw:.1f}" y="{ry0-rh+18:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">摆动主导区 w&lt;0.5: 开启 Λ_eff</text>')
    parts.append(f'  <text x="{rx0+0.75*rw:.1f}" y="{ry0-rh+18:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">支撑主导区 w≥0.5: 仅纯阻抗</text>')

    for v in [600, 700, 800]:
        yy = my_kp(v)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{v}</text>')
    for wv in [0.0, 0.25, 0.5, 0.75, 1.0]:
        xx = mx_r(wv)
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{wv:.2g}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+29:.1f}" text-anchor="end" font-size="12" fill="#1e293b">连续支撑权重 w_i</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-6:.1f}" font-size="12" fill="#1e293b">足端刚度 (N/m) &amp; 固件增益</text>')

    ws = np.linspace(0.0, 1.0, 100)
    kpx = (1.0 - ws) * 600.0 + ws * 700.0
    kpz = (1.0 - ws) * 600.0 + ws * 800.0
    kp_fw = (1.0 - ws) * 0.0 + ws * 5.0

    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.4" points="{_polyline(ws, kpz, mx_r, my_kp, 550.0, 850.0)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{_polyline(ws, kpx, mx_r, my_kp, 550.0, 850.0)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.4" stroke-dasharray="5,3" points="{_polyline(ws, kp_fw, mx_r, my_fw, 0.0, 6.0)}"/>')

    # Right-axis labels for fw Kp
    for fwv in [0.0, 2.5, 5.0]:
        yy = my_fw(fwv)
        parts.append(f'  <text x="{rx0+rw+6:.1f}" y="{yy+4:.1f}" font-size="12" fill="#0d9488">{fwv:.1f}</text>')

    parts.append('  <rect x="578" y="102" width="174" height="58" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#e2e8f0"/>')
    parts.append('  <line x1="586" y1="117" x2="606" y2="117" stroke="#dc2626" stroke-width="2.4"/><text x="612" y="121" font-size="12" font-weight="700" fill="#dc2626">K_p,z: 600 → 800 N/m</text>')
    parts.append('  <line x1="586" y1="133" x2="606" y2="133" stroke="#2563eb" stroke-width="2.4"/><text x="612" y="137" font-size="12" font-weight="700" fill="#2563eb">K_p,x: 600 → 700 N/m</text>')
    parts.append('  <line x1="586" y1="149" x2="606" y2="149" stroke="#0d9488" stroke-width="2.4" stroke-dasharray="5,3"/><text x="612" y="153" font-size="12" font-weight="700" fill="#0d9488">固件 K_p: 0 → 5.0 (右轴)</text>')
    parts.append('  <text x="750" y="396" text-anchor="middle" font-size="12" fill="#475569">连续权重插值消除布尔切换突变，使落脚阻抗顺滑过渡到支撑锚定</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4. proj_wheel_leg_lqr.svg
# ---------------------------------------------------------------------------
def build_wheel_leg_lqr_svg() -> str:
    parts = _svg_header(1000, 420)
    parts.append('  <text x="250" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">1. 偏置模型静态平衡兼容线 (A / B / C 三解)</text>')
    parts.append('  <text x="750" y="34" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">2. 1ms 离散 LQR 闭环瞬态响应（附录 A 参数）</text>')

    # Left panel: 10*theta_d + 20*phi_d = 1 and T_{p,d} = 2 - 10*theta_d
    lx0, ly0, lw, lh = 68.0, 344.0, 376.0, 272.0
    mx_l = lambda th: lx0 + ((th + 0.02) / 0.16) * lw
    my_phi = lambda phi: ly0 - ((phi + 0.02) / 0.10) * lh
    my_tp = lambda tp: ly0 - ((tp - 0.5) / 2.0) * lh

    for pv in [0.0, 0.02, 0.04, 0.06]:
        yy = my_phi(pv)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#2563eb">{pv:.2f}</text>')
    for tv in [0.0, 0.03, 0.06, 0.10, 0.12]:
        xx = mx_l(tv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{tv:.2f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0+lw+4:.1f}" y="{ly0+29:.1f}" text-anchor="end" font-size="12" fill="#1e293b">目标腿倾角 θ_d (rad)</text>')
    parts.append(f'  <text x="{lx0+6:.1f}" y="{ly0-lh-8:.1f}" font-size="12" fill="#2563eb">φ_d (rad, 左轴) / T_p,d (N·m, 右轴)</text>')

    ths = np.linspace(-0.01, 0.13, 80)
    phis = 0.05 - 0.5 * ths
    tps = 2.0 - 10.0 * ths
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{_polyline(ths, phis, mx_l, my_phi, -0.02, 0.08)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,3" points="{_polyline(ths, tps, mx_l, my_tp, 0.5, 2.5)}"/>')

    # Right axis ticks for T_p,d
    for tpv in [1.0, 1.4, 2.0]:
        yy = my_tp(tpv)
        parts.append(f'  <text x="{lx0+lw+6:.1f}" y="{yy+4:.1f}" font-size="12" fill="#d97706">{tpv:.1f}</text>')

    # Points A, C, B placed cleanly below-left of blue curve
    pts_abc = [
        ("A(0, 0.05)", 0.0, 0.05, 2.0, -4, 15, "start"),
        ("C(0.06, 0.02)", 0.06, 0.02, 1.4, -6, 15, "end"),
        ("B(0.10, 0)", 0.10, 0.0, 1.0, -6, 15, "end"),
    ]
    for lab, tv, pv, tpv, dx, dy, anchor in pts_abc:
        px, py = mx_l(tv), my_phi(pv)
        parts.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.2"/>')
        parts.append(f'  <text x="{px+dx:.1f}" y="{py+dy:.1f}" text-anchor="{anchor}" font-size="12" font-weight="700" fill="#991b1b">{lab}</text>')
        parts.append(f'  <circle cx="{px:.1f}" cy="{my_tp(tpv):.1f}" r="3.5" fill="#d97706" stroke="#ffffff" stroke-width="1"/>')

    parts.append('  <rect x="268" y="54" width="176" height="44" rx="6" fill="#ffffff" stroke="#e2e8f0"/>')
    parts.append('  <line x1="276" y1="70" x2="294" y2="70" stroke="#2563eb" stroke-width="2.5"/><text x="300" y="74" font-size="12" fill="#1d4ed8">φ_d = 0.05 - 0.5 θ_d</text>')
    parts.append('  <line x1="276" y1="87" x2="294" y2="87" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,3"/><text x="300" y="91" font-size="12" fill="#b45309">T_p,d = 2 - 10 θ_d (N·m)</text>')
    parts.append('  <text x="250" y="396" text-anchor="middle" font-size="12" fill="#475569">3 条自由度仅 2 个输入：目标姿态与平衡前馈必须落在兼容线上</text>')

    # Right panel: 1ms DARE closed-loop simulation from Appendix A
    mw, Iw, r = 0.6, 0.016, 0.06
    ml, Il, a = 4.0, 0.06, 0.11
    mb, Ib, L, b = 20.0, 0.5, 0.15, 0.05
    g, Ts = 9.8, 0.001
    me = mw + Iw / (r**2)
    M0 = np.array([[me + ml + mb, ml * a + mb * L, mb * b], [ml * a + mb * L, Il + ml * a * a + mb * L * L, mb * L * b], [mb * b, mb * L * b, Ib + mb * b * b]])
    Kg = np.diag([0.0, g * (ml * a + mb * L), g * mb * b])
    Bu = np.array([[1.0 / r, 0.0], [-1.0, 1.0], [0.0, -1.0]])
    D = np.linalg.solve(M0, Kg)
    E = np.linalg.solve(M0, Bu)
    A = np.zeros((6, 6))
    B = np.zeros((6, 2))
    A[0, 1] = A[2, 3] = A[4, 5] = 1.0
    A[1, 0], A[1, 4] = D[1, 1], D[1, 2]
    A[3, 0], A[3, 4] = D[0, 1], D[0, 2]
    A[5, 0], A[5, 4] = D[2, 1], D[2, 2]
    B[1, :], B[3, :], B[5, :] = E[1, :], E[0, :], E[2, :]
    aug = np.zeros((8, 8))
    aug[:6, :6], aug[:6, 6:] = A, B
    exp_aug = expm(aug * Ts)
    Ad, Bd = exp_aug[:6, :6], exp_aug[:6, 6:]
    Qc, Rc = np.diag([300.0, 20.0, 80.0, 10.0, 400.0, 20.0]), np.diag([0.5, 0.5])
    Qd, Rd = Qc * Ts, Rc * Ts
    Pd = solve_discrete_are(Ad, Bd, Qd, Rd)
    Kd = np.linalg.solve(Rd + Bd.T @ Pd @ Bd, Bd.T @ Pd @ Ad)

    steps = 1500
    e = np.array([0.01, 0.10, 0.02, 0.03, -0.01, -0.04])
    ts = np.arange(steps) * Ts
    hist_th = np.zeros(steps)
    hist_phi = np.zeros(steps)
    hist_tw = np.zeros(steps)
    hist_tp = np.zeros(steps)
    for k in range(steps):
        u = -Kd @ e
        hist_th[k] = np.rad2deg(e[0])
        hist_phi[k] = np.rad2deg(e[4])
        hist_tw[k], hist_tp[k] = u[0], u[1]
        e = Ad @ e + Bd @ u

    # Sub-strip top: angles (deg), Sub-strip bottom: torques (N·m)
    rx0, rw = 572.0, 386.0
    mx_r = lambda tv: rx0 + (tv / 1.5) * rw

    # Top strip: y from 72 to 198 (0 deg centered at 135)
    ty0, th_half = 135.0, 56.0
    my_ang = lambda deg: ty0 - (deg / 1.1) * th_half
    for dv in [-1.0, 0.0, 1.0]:
        yy = my_ang(dv)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-6:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{dv:+.1f}°</text>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{my_ang(-1.15):.1f}" x2="{rx0:.1f}" y2="{my_ang(1.15):.1f}" stroke="#1e293b" stroke-width="1.4"/>')
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.2" points="{_polyline(ts[::5], hist_th[::5], mx_r, my_ang, -1.1, 1.1)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5,3" points="{_polyline(ts[::5], hist_phi[::5], mx_r, my_ang, -1.1, 1.1)}"/>')
    parts.append('  <text x="954" y="88" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">腿倾角 θ (°)</text>')
    parts.append('  <text x="954" y="104" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">机身 Pitch φ (°)</text>')

    # Bottom strip: torques y from 228 to 354 (0 N·m at 291)
    by0, bh_half = 291.0, 56.0
    my_trq = lambda tau: by0 - (tau / 2.2) * bh_half
    for tv in [-2.0, 0.0, 2.0]:
        yy = my_trq(tv)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-6:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{tv:+.1f}</text>')
    for ts_tick in [0.0, 0.5, 1.0, 1.5]:
        xx = mx_r(ts_tick)
        parts.append(f'  <line x1="{xx:.1f}" y1="{my_ang(-1.1):.1f}" x2="{xx:.1f}" y2="{my_ang(1.1):.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'  <line x1="{xx:.1f}" y1="{my_trq(-2.1):.1f}" x2="{xx:.1f}" y2="{my_trq(2.1):.1f}" stroke="#e2e8f0" stroke-width="0.9"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{my_trq(-2.2)+14:.1f}" text-anchor="middle" font-size="12" fill="#475569">{ts_tick:.1f}s</text>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{my_trq(-2.2):.1f}" x2="{rx0:.1f}" y2="{my_trq(2.2):.1f}" stroke="#1e293b" stroke-width="1.4"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{by0:.1f}" x2="{rx0+rw+8:.1f}" y2="{by0:.1f}" stroke="#64748b" stroke-width="1.1"/>')
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.2" points="{_polyline(ts[::5], hist_tw[::5], mx_r, my_trq, -2.2, 2.2)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,3" points="{_polyline(ts[::5], hist_tp[::5], mx_r, my_trq, -2.2, 2.2)}"/>')
    parts.append('  <text x="954" y="244" text-anchor="end" font-size="12" font-weight="700" fill="#0d9488">轮力矩 T_w (N·m): 初值 +1.61</text>')
    parts.append('  <text x="954" y="260" text-anchor="end" font-size="12" font-weight="700" fill="#d97706">髋力矩 T_p (N·m): 初值 -1.06</text>')
    parts.append('  <text x="750" y="396" text-anchor="middle" font-size="12" fill="#475569">闭环极点最大模 0.99875&lt;1；6 维状态与双通道控制力矩 1.5s 内平滑衰减</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "eng_motor_id_and_timing.svg": build_motor_id_and_timing_svg,
        "proj_bicycle_balance_and_turn.svg": build_bicycle_balance_and_turn_svg,
        "proj_quadruped_wbclite.svg": build_quadruped_wbclite_svg,
        "proj_wheel_leg_lqr.svg": build_wheel_leg_lqr_svg,
    }
    for name, fn in builders.items():
        svg_text = fn()
        ET.fromstring(svg_text)
        out = FIG_DIR / name
        out.write_text(svg_text, encoding="utf-8")
        print(f"Generated & XML-validated: {out}")


if __name__ == "__main__":
    main()
