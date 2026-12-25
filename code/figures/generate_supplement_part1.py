"""生成前四批核心专题补充矢量图（Part 1：SVG 1–5）。

输出目录: docs/assets/figures/
1. taylor_and_hessian_curvature.svg  — 一维泰勒展开阶次误差与二维 Hessian 正定碗/鞍点等值线
2. so3_manifold_exp_log.svg          — SO(3) 球面流形 Exp/Log 映射与左乘/右乘扰动对比
3. chi2_and_wls_map_fusion.svg       — chi^2(k) 卡方分布 95% 尾部分位数与 1D WLS/MAP 抛物线求和
4. dh_vs_mdh_and_2r_ik.svg           — 标准/改进 DH 坐标系对比与 2R 逆解双构型及 DLS 奇异抑制曲线
5. closed_chain_and_cmm_momentum.svg — 五杆闭链主动关节切向速度合成与质心动力学 CMM 力矩聚合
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


def _svg_header(width: int = 880, height: int = 415, div_x: float = 440, div_y2: float = 393) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        f'  <rect x="4" y="4" width="{width - 8}" height="{height - 8}" rx="12" '
        f'fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <line x1="{div_x:.0f}" y1="20" x2="{div_x:.0f}" y2="{div_y2:.0f}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
    ]


# ---------------------------------------------------------------------------
# 1. taylor_and_hessian_curvature.svg
# ---------------------------------------------------------------------------
def build_taylor_and_hessian_svg() -> str:
    parts = _svg_header(920, 440, 460, 404)
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 一阶切线 vs 二阶泰勒曲率逼近 (x₀=1.0)</text>')

    x0_px, y0_px, w_px, h_px = 68.0, 326.0, 356.0, 236.0
    x_min, x_max = 0.0, 2.25
    y_min, y_max = 0.5, 3.05

    def lx(xv: float) -> float:
        return x0_px + ((xv - x_min) / (x_max - x_min)) * w_px

    def ly(yv: float) -> float:
        return y0_px - ((yv - y_min) / (y_max - y_min)) * h_px

    for xt in [0.0, 0.5, 1.0, 1.5, 2.0]:
        gx = lx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="90" x2="{gx:.1f}" y2="{y0_px:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{y0_px + 20:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.1f}</text>')
    for yt in [1.0, 1.5, 2.0, 2.5, 3.0]:
        gy = ly(yt)
        parts.append(f'  <line x1="{x0_px:.1f}" y1="{gy:.1f}" x2="{x0_px + w_px:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{x0_px - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px + w_px + 12:.1f}" y2="{y0_px:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px:.1f}" y2="76" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{x0_px + w_px + 14:.1f}" y="{y0_px + 4:.1f}" font-size="12" font-style="italic" fill="#334155">x</text>')
    parts.append(f'  <text x="{x0_px + 6:.1f}" y="70" text-anchor="start" font-size="12" font-style="italic" fill="#334155">f(x)</text>')

    def f_true(x: np.ndarray | float):
        return np.cos(x) + 0.65 * x * x

    x0 = 1.0
    f0 = float(f_true(x0))
    df0 = float(-np.sin(x0) + 1.30 * x0)
    d2f0 = float(-np.cos(x0) + 1.30)

    xs = np.linspace(0.05, 2.20, 120)
    ys_true = f_true(xs)
    ys_lin = f0 + df0 * (xs - x0)
    ys_quad = f0 + df0 * (xs - x0) + 0.5 * d2f0 * (xs - x0) ** 2

    def poly(ys: np.ndarray) -> str:
        pts = []
        for xv, yv in zip(xs, ys):
            if y_min - 0.1 <= yv <= y_max + 0.05:
                pts.append(f"{lx(float(xv)):.1f},{ly(float(yv)):.1f}")
        return " ".join(pts)

    parts.append(f'  <polyline points="{poly(ys_true)}" fill="none" stroke="#1e293b" stroke-width="2.8"/>')
    parts.append(f'  <polyline points="{poly(ys_quad)}" fill="none" stroke="#0d9488" stroke-width="2.2" stroke-dasharray="7,3"/>')
    parts.append(f'  <polyline points="{poly(ys_lin)}" fill="none" stroke="#6d28d9" stroke-width="2.0" stroke-dasharray="4,4"/>')

    x_eval = 2.0
    yt_eval = float(f_true(x_eval))
    yl_eval = f0 + df0 * (x_eval - x0)
    yq_eval = f0 + df0 * (x_eval - x0) + 0.5 * d2f0 * (x_eval - x0) ** 2

    parts.append(f'  <line x1="{lx(x0):.1f}" y1="{y0_px:.1f}" x2="{lx(x0):.1f}" y2="{ly(f0):.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3,3"/>')
    parts.append(f'  <circle cx="{lx(x0):.1f}" cy="{ly(f0):.1f}" r="5.0" fill="#1e293b" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{lx(x0):.1f}" y="{ly(f0) + 26:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">x₀=1.0</text>')

    parts.append(f'  <line x1="{lx(x_eval):.1f}" y1="{ly(yt_eval):.1f}" x2="{lx(x_eval):.1f}" y2="{ly(yl_eval):.1f}" stroke="#d97706" stroke-width="2.5"/>')
    parts.append(f'  <circle cx="{lx(x_eval):.1f}" cy="{ly(yt_eval):.1f}" r="4.2" fill="#1e293b"/>')
    parts.append(f'  <circle cx="{lx(x_eval):.1f}" cy="{ly(yq_eval):.1f}" r="4.2" fill="#0d9488"/>')
    parts.append(f'  <circle cx="{lx(x_eval):.1f}" cy="{ly(yl_eval):.1f}" r="4.2" fill="#6d28d9"/>')

    parts.append(f'  <text x="{lx(x_eval) - 10:.1f}" y="{ly(yt_eval) - 8:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#1e293b">真实 f(x)</text>')
    parts.append(f'  <text x="{lx(1.75):.1f}" y="{ly(yl_eval) + 24:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">1阶切线</text>')
    parts.append(f'  <text x="{lx(1.76):.1f}" y="{ly(yq_eval) + 20:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#0f766e">2阶泰勒</text>')
    parts.append(f'  <text x="{lx(x_eval) + 8:.1f}" y="{ly(0.5*(yt_eval + yl_eval)) + 4:.1f}" font-size="12" font-weight="700" fill="#92400e">O(δ²)</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">梯度给出切线斜率，Hessian 刻画二阶弯曲率</text>')

    # ================= 右面板: SPD 正定碗 vs 不定鞍点等值线 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 二阶 Hessian 正定碗 vs 鞍点等值线</text>')

    c1x, c1y = 574.0, 208.0
    parts.append('  <text x="574" y="72" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">H ≻ 0 (λ₁, λ₂ &gt; 0)</text>')
    parts.append(f'  <line x1="484" y1="{c1y:.1f}" x2="664" y2="{c1y:.1f}" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{c1x:.1f}" y1="296" x2="{c1x:.1f}" y2="112" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')

    ang = math.radians(-28)
    ca, sa = math.cos(ang), math.sin(ang)
    t_arr = np.linspace(0, 2 * math.pi, 90)
    for lvl, opac in [(1.0, 0.08), (0.72, 0.12), (0.46, 0.18), (0.24, 0.25)]:
        rx, ry = 76.0 * lvl, 36.0 * lvl
        pts = []
        for t in t_arr:
            ex = rx * math.cos(t)
            ey = ry * math.sin(t)
            px = c1x + ca * ex - sa * ey
            py = c1y - (sa * ex + ca * ey)
            pts.append(f"{px:.1f},{py:.1f}")
        parts.append(f'  <polygon points="{" ".join(pts)}" fill="#0d9488" fill-opacity="{opac:.2f}" stroke="#0d9488" stroke-width="1.5"/>')

    parts.append(f'  <circle cx="{c1x:.1f}" cy="{c1y:.1f}" r="4.5" fill="#0f766e" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append('  <text x="574" y="320" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">唯一全局极小 x*</text>')
    parts.append('  <text x="574" y="340" text-anchor="middle" font-size="12" fill="#475569">全方向向上弯曲</text>')

    c2x, c2y = 796.0, 208.0
    parts.append('  <text x="796" y="72" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">H 不定 (λ₁&gt;0&gt;λ₂)</text>')
    parts.append(f'  <line x1="704" y1="{c2y:.1f}" x2="888" y2="{c2y:.1f}" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{c2x:.1f}" y1="296" x2="{c2x:.1f}" y2="112" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arrow-gray)"/>')

    parts.append(f'  <line x1="{c2x - 68:.1f}" y1="{c2y - 68:.1f}" x2="{c2x + 68:.1f}" y2="{c2y + 68:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{c2x - 68:.1f}" y1="{c2y + 68:.1f}" x2="{c2x + 68:.1f}" y2="{c2y - 68:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="4,3"/>')

    s_ts = np.linspace(-1.25, 1.25, 45)
    for a in [18.0, 34.0]:
        for sgn in [+1.0, -1.0]:
            pts = []
            for t in s_ts:
                px = c2x + sgn * a * math.cosh(t)
                py = c2y - a * math.sinh(t)
                if 710 <= px <= 882 and 122 <= py <= 288:
                    pts.append(f"{px:.1f},{py:.1f}")
            parts.append(f'  <polyline points="{" ".join(pts)}" fill="none" stroke="#2563eb" stroke-width="1.8"/>')
        for sgn in [+1.0, -1.0]:
            pts = []
            for t in s_ts:
                px = c2x + a * math.sinh(t)
                py = c2y - sgn * a * math.cosh(t)
                if 710 <= px <= 882 and 122 <= py <= 288:
                    pts.append(f"{px:.1f},{py:.1f}")
            parts.append(f'  <polyline points="{" ".join(pts)}" fill="none" stroke="#d97706" stroke-width="1.8"/>')

    parts.append(f'  <circle cx="{c2x:.1f}" cy="{c2y:.1f}" r="4.5" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{c2x + 48:.1f}" y="{c2y + 18:.1f}" font-size="12" font-weight="700" fill="#1e40af">+↑</text>')
    parts.append(f'  <text x="{c2x + 12:.1f}" y="{c2y - 54:.1f}" font-size="12" font-weight="700" fill="#92400e">-↓</text>')
    parts.append('  <text x="796" y="320" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">鞍点 (∇f=0)</text>')
    parts.append('  <text x="796" y="340" text-anchor="middle" font-size="12" fill="#475569">需 λI 正则化</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">SQP 要求 Hessian 正定或加阻尼消除负曲率</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">局部二阶展开 f(x+d) ≈ f(x) + ∇fᵀd + ½dᵀHd 决定下降方向与步长曲率约束</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. so3_manifold_exp_log.svg
# ---------------------------------------------------------------------------
def build_so3_manifold_svg() -> str:
    parts = _svg_header(920, 440, 460, 404)
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. SO(3) 流形与切空间 Exp/Log 映射</text>')

    parts.append('  <path d="M 52 288 A 195 160 0 0 1 404 288" fill="#f5f3ff" fill-opacity="0.7" stroke="#6d28d9" stroke-width="2.4"/>')
    parts.append('  <path d="M 52 288 A 195 55 0 0 0 404 288" fill="none" stroke="#a78bfa" stroke-width="1.4" stroke-dasharray="5,4"/>')
    parts.append('  <text x="228" y="308" text-anchor="middle" font-size="13" font-weight="700" fill="#4c1d95">李群流形 SO(3)</text>')
    parts.append('  <text x="228" y="358" text-anchor="middle" font-size="12" fill="#4c1d95">非欧氏空间: R₁+R₂ ∉ SO(3)</text>')

    rx, ry = 198.0, 178.0
    parts.append('  <polygon points="74,178 242,102 368,144 202,220" fill="#fef3c7" fill-opacity="0.65" stroke="#d97706" stroke-width="1.8"/>')
    parts.append('  <text x="150" y="128" font-size="12" font-weight="700" fill="#92400e">切空间 so(3) ≅ ℝ³</text>')

    parts.append(f'  <circle cx="{rx:.1f}" cy="{ry:.1f}" r="5.5" fill="#1e293b" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{rx - 14:.1f}" y="{ry + 18:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#1e293b">基准 R</text>')

    tx, ty = 306.0, 152.0
    parts.append(f'  <line x1="{rx:.1f}" y1="{ry:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#d97706" stroke-width="2.6" marker-end="url(#arrow-amber)"/>')
    parts.append('  <text x="262" y="148" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">扰动 φ</text>')

    r2x, r2y = 326.0, 226.0
    parts.append(f'  <path d="M {rx:.1f} {ry:.1f} Q 272 188 {r2x:.1f} {r2y:.1f}" fill="none" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <circle cx="{r2x:.1f}" cy="{r2y:.1f}" r="5.2" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{r2x + 8:.1f}" y="{r2y + 4:.1f}" font-size="12" font-weight="700" fill="#0f766e">R\'=R·Exp(φ)</text>')

    parts.append(f'  <path d="M {tx:.1f} {ty + 4:.1f} Q 332 184 {r2x + 2:.1f} {r2y - 8:.1f}" fill="none" stroke="#2563eb" stroke-width="2.0" stroke-dasharray="4,3" marker-end="url(#arrow-blue)"/>')
    parts.append('  <text x="348" y="182" font-size="12" font-weight="700" fill="#1e40af">Exp(φ)</text>')
    parts.append(f'  <path d="M {r2x - 8:.1f} {r2y + 10:.1f} Q 248 232 {rx + 10:.1f} {ry + 12:.1f}" fill="none" stroke="#6d28d9" stroke-width="1.8" stroke-dasharray="4,3" marker-end="url(#arrow-purple)"/>')
    parts.append('  <text x="278" y="250" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">Log(RᵀR\')</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">增量 φ 在切空间计算，经 Exp 保正交卷回球面</text>')

    # ================= 右面板: 左乘扰动 (世界系) vs 右乘扰动 (机体系) =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 左乘 Exp(δφ)R vs 右乘 R Exp(δθ)</text>')

    parts.append('  <rect x="476" y="54" width="424" height="148" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="490" y="76" font-size="12.5" font-weight="700" fill="#1e40af">左乘 Exp(δφ)R：绕世界固定轴旋转</text>')

    w_ox, w_oy = 538.0, 174.0
    parts.append(f'  <line x1="{w_ox:.1f}" y1="{w_oy:.1f}" x2="{w_ox + 48:.1f}" y2="{w_oy:.1f}" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <line x1="{w_ox:.1f}" y1="{w_oy:.1f}" x2="{w_ox:.1f}" y2="{w_oy - 48:.1f}" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-gray)"/>')
    parts.append(f'  <text x="{w_ox - 16:.1f}" y="{w_oy + 4:.1f}" font-size="12" font-weight="700" fill="#475569">W</text>')
    parts.append(f'  <path d="M {w_ox - 14:.1f} {w_oy - 36:.1f} A 16 10 0 1 1 {w_ox + 14:.1f} {w_oy - 36:.1f}" fill="none" stroke="#2563eb" stroke-width="2.0" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <text x="{w_ox + 18:.1f}" y="{w_oy - 44:.1f}" font-size="12" font-weight="700" fill="#1e40af">δφ</text>')

    bx1, by1 = 674.0, 152.0
    parts.append(f'  <g transform="translate({bx1:.1f},{by1:.1f}) rotate(-28)">')
    parts.append('    <rect x="-20" y="-12" width="40" height="24" rx="4" fill="#e2e8f0" stroke="#64748b" stroke-width="1.5"/>')
    parts.append('    <line x1="0" y1="0" x2="34" y2="0" stroke="#64748b" stroke-width="1.6" marker-end="url(#arrow-gray)"/>')
    parts.append('  </g>')
    parts.append(f'  <text x="{bx1:.1f}" y="{by1 + 32:.1f}" text-anchor="middle" font-size="12" fill="#475569">原姿态 R</text>')

    bx2, by2 = 812.0, 134.0
    parts.append(f'  <path d="M {bx1 + 26:.1f} {by1 - 6:.1f} Q 742 124 {bx2 - 26:.1f} {by2 + 6:.1f}" fill="none" stroke="#2563eb" stroke-width="2.0" stroke-dasharray="4,3" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <g transform="translate({bx2:.1f},{by2:.1f}) rotate(-10)">')
    parts.append('    <rect x="-20" y="-12" width="40" height="24" rx="4" fill="#eff6ff" stroke="#2563eb" stroke-width="2.0"/>')
    parts.append('    <line x1="0" y1="0" x2="36" y2="0" stroke="#2563eb" stroke-width="2.0" marker-end="url(#arrow-blue)"/>')
    parts.append('  </g>')
    parts.append(f'  <text x="{bx2:.1f}" y="{by2 + 36:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">Exp(δφ) R</text>')

    parts.append('  <rect x="476" y="214" width="424" height="148" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="490" y="236" font-size="12.5" font-weight="700" fill="#0f766e">右乘 R Exp(δθ)：绕机身局部轴旋转</text>')

    rcx, rcy = 576.0, 304.0
    parts.append(f'  <g transform="translate({rcx:.1f},{rcy:.1f}) rotate(-28)">')
    parts.append('    <rect x="-24" y="-14" width="48" height="28" rx="4" fill="#f0fdfa" stroke="#0d9488" stroke-width="2.0"/>')
    parts.append('    <line x1="0" y1="0" x2="48" y2="0" stroke="#6d28d9" stroke-width="2.0" marker-end="url(#arrow-purple)"/>')
    parts.append('    <line x1="0" y1="0" x2="0" y2="-44" stroke="#0d9488" stroke-width="2.0" marker-end="url(#arrow-teal)"/>')
    parts.append('    <path d="M 30 -16 A 14 14 0 0 1 30 16" fill="none" stroke="#d97706" stroke-width="2.0" marker-end="url(#arrow-amber)"/>')
    parts.append('  </g>')
    parts.append(f'  <text x="{rcx:.1f}" y="{rcy + 42:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">机身轴 x_B, z_B</text>')
    parts.append(f'  <text x="{rcx + 82:.1f}" y="{rcy - 26:.1f}" font-size="12" font-weight="700" fill="#92400e">δθ 对齐机载陀螺轴</text>')
    parts.append(f'  <text x="{rcx + 82:.1f}" y="{rcy - 2:.1f}" font-size="12" fill="#475569">伴随关系: δφ = R·δθ</text>')
    parts.append(f'  <text x="{rcx + 82:.1f}" y="{rcy + 22:.1f}" font-size="12" fill="#475569">ESKF / 点面雅可比标配</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">雅可比推导须先固定左/右扰动，二者差伴随 R</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">SO(3)/SE(3) 存姿态，切空间 so(3)/se(3) 算增量，Exp 保正交映射回流形</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. chi2_and_wls_map_fusion.svg
# ---------------------------------------------------------------------------
def build_chi2_and_wls_svg() -> str:
    parts = _svg_header(920, 440, 460, 404)
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. χ²(k) 卡方密度与 95% 门限</text>')

    x0_px, y0_px, w_px, h_px = 68.0, 326.0, 356.0, 236.0
    xv_min, xv_max = 0.0, 12.0
    yv_min, yv_max = 0.0, 0.55

    def cx(x: float) -> float:
        return x0_px + (x / xv_max) * w_px

    def cy(y: float) -> float:
        return y0_px - (y / yv_max) * h_px

    for xt in [0, 2, 4, 6, 8, 10, 12]:
        gx = cx(float(xt))
        parts.append(f'  <line x1="{gx:.1f}" y1="90" x2="{gx:.1f}" y2="{y0_px:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{y0_px + 20:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt}</text>')
    for yt in [0.1, 0.2, 0.3, 0.4, 0.5]:
        gy = cy(yt)
        parts.append(f'  <line x1="{x0_px:.1f}" y1="{gy:.1f}" x2="{x0_px + w_px:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{x0_px - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yt:.1f}</text>')

    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px + w_px + 12:.1f}" y2="{y0_px:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{x0_px:.1f}" y1="{y0_px:.1f}" x2="{x0_px:.1f}" y2="74" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{x0_px + w_px + 14:.1f}" y="{y0_px + 4:.1f}" font-size="12" font-style="italic" fill="#334155">d²</text>')

    def chi2_pdf(x: np.ndarray, k: int) -> np.ndarray:
        coef = 1.0 / ((2.0 ** (k / 2.0)) * math.gamma(k / 2.0))
        return coef * (x ** (k / 2.0 - 1.0)) * np.exp(-x / 2.0)

    xs = np.linspace(0.38, 11.8, 160)
    curves = [
        (1, "#6d28d9", 3.8415),
        (2, "#0d9488", 5.9915),
        (3, "#d97706", 7.8147),
    ]
    tail_xs = np.linspace(5.9915, 11.8, 60)
    tail_ys = chi2_pdf(tail_xs, 2)
    poly_tail = [f"{cx(5.9915):.1f},{cy(0):.1f}"]
    poly_tail += [f"{cx(float(xv)):.1f},{cy(float(yv)):.1f}" for xv, yv in zip(tail_xs, tail_ys)]
    poly_tail.append(f"{cx(11.8):.1f},{cy(0):.1f}")
    parts.append(f'  <polygon points="{" ".join(poly_tail)}" fill="#d97706" fill-opacity="0.14"/>')

    for k, color, thresh in curves:
        ys = chi2_pdf(xs, k)
        pts = [f"{cx(float(xv)):.1f},{cy(min(float(yv), yv_max)):.1f}" for xv, yv in zip(xs, ys)]
        parts.append(f'  <polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        y_th = float(chi2_pdf(np.array([thresh]), k)[0])
        parts.append(f'  <line x1="{cx(thresh):.1f}" y1="{y0_px:.1f}" x2="{cx(thresh):.1f}" y2="{cy(y_th):.1f}" stroke="{color}" stroke-width="1.5" stroke-dasharray="4,3"/>')
        parts.append(f'  <circle cx="{cx(thresh):.1f}" cy="{cy(y_th):.1f}" r="3.8" fill="{color}"/>')

    parts.append('  <rect x="242" y="88" width="180" height="78" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#e2e8f0" stroke-width="1.0"/>')
    parts.append('  <line x1="252" y1="108" x2="274" y2="108" stroke="#6d28d9" stroke-width="2.4"/>')
    parts.append('  <text x="280" y="112" font-size="12" font-weight="700" fill="#4c1d95">k=1 (门限 3.84)</text>')
    parts.append('  <line x1="252" y1="130" x2="274" y2="130" stroke="#0d9488" stroke-width="2.4"/>')
    parts.append('  <text x="280" y="134" font-size="12" font-weight="700" fill="#0f766e">k=2 (门限 5.99)</text>')
    parts.append('  <line x1="252" y1="152" x2="274" y2="152" stroke="#d97706" stroke-width="2.4"/>')
    parts.append('  <text x="280" y="156" font-size="12" font-weight="700" fill="#92400e">k=3 (门限 7.81)</text>')
    parts.append(f'  <text x="{cx(9.1):.1f}" y="{cy(0.09):.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">5% 拒绝尾区</text>')
    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">白化残差 d²=yᵀS⁻¹y 服从自由度 k=dim(z) 的 χ²</text>')

    # ================= 右面板: 1D WLS/MAP 与 KF 同源代价抛物线 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. WLS/MAP 与 KF 同源 (x⁻=2.5, z=3.0 → x*=2.9)</text>')
    rx0, ry0, rw, rh = 516.0, 326.0, 356.0, 236.0
    vx_min, vx_max = 2.15, 3.30
    vj_min, vj_max = 0.0, 12.0

    def wx(x: float) -> float:
        return rx0 + ((x - vx_min) / (vx_max - vx_min)) * rw

    def wy(j: float) -> float:
        return ry0 - ((j - vj_min) / (vj_max - vj_min)) * rh

    for xt in [2.3, 2.5, 2.7, 2.9, 3.1, 3.3]:
        gx = wx(xt)
        parts.append(f'  <line x1="{gx:.1f}" y1="90" x2="{gx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ry0 + 20:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{xt:.1f}</text>')
    for jt in [0.0, 3.0, 6.0, 9.0, 12.0]:
        gy = wy(jt)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{gy:.1f}" x2="{rx0 + rw:.1f}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{jt:.0f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 12:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="74" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 14:.1f}" y="{ry0 + 4:.1f}" font-size="12" font-style="italic" fill="#334155">x</text>')
    parts.append(f'  <text x="{rx0 + 6:.1f}" y="70" text-anchor="start" font-size="12" fill="#334155">J(x)</text>')

    xs2 = np.linspace(vx_min + 0.02, vx_max - 0.02, 160)
    j_prior = 12.5 * (xs2 - 2.5) ** 2
    j_meas = 50.0 * (xs2 - 3.0) ** 2
    j_total = j_prior + j_meas

    def wpoly(ys: np.ndarray) -> str:
        pts = [f"{wx(float(xv)):.1f},{wy(float(yv)):.1f}" for xv, yv in zip(xs2, ys) if yv <= vj_max]
        return " ".join(pts)

    parts.append(f'  <polyline points="{wpoly(j_prior)}" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4"/>')
    parts.append(f'  <polyline points="{wpoly(j_meas)}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <polyline points="{wpoly(j_total)}" fill="none" stroke="#0d9488" stroke-width="3.0"/>')

    parts.append(f'  <line x1="{wx(2.9):.1f}" y1="{ry0:.1f}" x2="{wx(2.9):.1f}" y2="{wy(2.5):.1f}" stroke="#0d9488" stroke-width="1.5" stroke-dasharray="3,3"/>')
    parts.append(f'  <circle cx="{wx(2.9):.1f}" cy="{wy(2.5):.1f}" r="5.2" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>')

    parts.append(f'  <text x="{wx(2.30):.1f}" y="{wy(4.8):.1f}" font-size="12" font-weight="700" fill="#1e40af">先验 (w=25)</text>')
    parts.append(f'  <text x="{wx(3.28):.1f}" y="{wy(6.8):.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#92400e">观测 (w=100)</text>')
    parts.append(f'  <line x1="{wx(2.9):.1f}" y1="{wy(5.2):.1f}" x2="{wx(2.9):.1f}" y2="{wy(2.85):.1f}" stroke="#0f766e" stroke-width="1.4" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <rect x="{wx(2.9) - 56:.1f}" y="{wy(6.6):.1f}" width="112" height="24" rx="4" fill="#ffffff" fill-opacity="0.94" stroke="#0d9488" stroke-width="1.0"/>')
    parts.append(f'  <text x="{wx(2.9):.1f}" y="{wy(6.6) + 16:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">极小点 x*=2.90</text>')
    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">信息权重越大抛物线越陡，极小点与 KF 更新一致</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">信息矩阵 Σ⁻¹ 统一了 WLS/MAP 融合权重与卡方异常检验马氏度量</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4. dh_vs_mdh_and_2r_ik.svg
# ---------------------------------------------------------------------------
def build_dh_vs_mdh_and_2r_ik_svg() -> str:
    parts = _svg_header(920, 440, 460, 404)
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 标准 DH (SDH) vs 改进 DH (MDH) 建系差异</text>')

    # 上: 标准 DH
    parts.append('  <rect x="20" y="54" width="422" height="146" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="34" y="76" font-size="12" font-weight="700" fill="#1e40af">SDH：坐标系 {i} 固连于第 i 连杆末端 (关节 i+1)</text>')
    parts.append('  <line x1="76" y1="152" x2="76" y2="96" stroke="#64748b" stroke-width="2.0" stroke-dasharray="4,3"/>')
    parts.append('  <line x1="354" y1="152" x2="354" y2="96" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="4,3"/>')
    parts.append('  <rect x="66" y="140" width="20" height="22" rx="4" fill="#cbd5e1" stroke="#475569" stroke-width="1.5"/>')
    parts.append('  <rect x="344" y="140" width="20" height="22" rx="4" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>')
    parts.append('  <rect x="86" y="145" width="258" height="12" rx="4" fill="#e2e8f0" stroke="#64748b" stroke-width="1.2"/>')
    parts.append('  <line x1="76" y1="152" x2="112" y2="152" stroke="#64748b" stroke-width="1.8" marker-end="url(#arrow-gray)"/>')
    parts.append('  <line x1="354" y1="152" x2="402" y2="152" stroke="#d97706" stroke-width="2.0" marker-end="url(#arrow-amber)"/>')
    parts.append('  <line x1="354" y1="152" x2="354" y2="106" stroke="#2563eb" stroke-width="2.0" marker-end="url(#arrow-blue)"/>')
    parts.append('  <text x="76" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">关节 i ({i-1})</text>')
    parts.append('  <text x="354" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">关节 i+1 ({i})</text>')
    parts.append('  <text x="215" y="134" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">连杆 i (aᵢ, αᵢ)</text>')

    # 下: 改进 DH
    parts.append('  <rect x="20" y="212" width="422" height="146" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    parts.append('  <text x="34" y="234" font-size="12" font-weight="700" fill="#0f766e">MDH：坐标系 {i} 直接建于第 i 关节驱动轴本身</text>')
    parts.append('  <line x1="76" y1="310" x2="76" y2="254" stroke="#0d9488" stroke-width="2.2" stroke-dasharray="4,3"/>')
    parts.append('  <line x1="354" y1="310" x2="354" y2="254" stroke="#64748b" stroke-width="2.0" stroke-dasharray="4,3"/>')
    parts.append('  <rect x="66" y="298" width="20" height="22" rx="4" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.8"/>')
    parts.append('  <rect x="344" y="298" width="20" height="22" rx="4" fill="#cbd5e1" stroke="#475569" stroke-width="1.5"/>')
    parts.append('  <rect x="86" y="303" width="258" height="12" rx="4" fill="#e2e8f0" stroke="#64748b" stroke-width="1.2"/>')
    parts.append('  <line x1="76" y1="310" x2="124" y2="310" stroke="#d97706" stroke-width="2.0" marker-end="url(#arrow-amber)"/>')
    parts.append('  <line x1="76" y1="310" x2="76" y2="264" stroke="#0d9488" stroke-width="2.0" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="76" y="340" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">关节 i ({i})</text>')
    parts.append('  <text x="354" y="340" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">关节 i+1 ({i+1})</text>')
    parts.append('  <text x="215" y="292" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">连杆 i (aᵢ₋₁, αᵢ₋₁)</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">SDH: Rz·Tz·Tx·Rx；MDH 顺序对称反置</text>')

    # ================= 右面板: 2R 逆运动学双解 + DLS 奇异增益抑制 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 2R 双解构型与奇异阻尼 DLS 增益</text>')

    parts.append('  <rect x="476" y="54" width="424" height="146" rx="8" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.2"/>')
    b_x, b_y = 556.0, 146.0
    e1_x, e1_y = 660.0, 100.0
    e2_x, e2_y = 648.0, 174.0
    t_x, t_y = 752.0, 126.0

    parts.append(f'  <line x1="{b_x:.1f}" y1="{b_y:.1f}" x2="{e1_x:.1f}" y2="{e1_y:.1f}" stroke="#6d28d9" stroke-width="4.0" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{e1_x:.1f}" y1="{e1_y:.1f}" x2="{t_x:.1f}" y2="{t_y:.1f}" stroke="#6d28d9" stroke-width="3.6" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{b_x:.1f}" y1="{b_y:.1f}" x2="{e2_x:.1f}" y2="{e2_y:.1f}" stroke="#0d9488" stroke-width="3.4" stroke-dasharray="6,3" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{e2_x:.1f}" y1="{e2_y:.1f}" x2="{t_x:.1f}" y2="{t_y:.1f}" stroke="#0d9488" stroke-width="3.0" stroke-dasharray="6,3" stroke-linecap="round"/>')

    parts.append(f'  <circle cx="{b_x:.1f}" cy="{b_y:.1f}" r="5.5" fill="#1e293b"/>')
    parts.append(f'  <circle cx="{e1_x:.1f}" cy="{e1_y:.1f}" r="4.8" fill="#6d28d9" stroke="#ffffff" stroke-width="1.4"/>')
    parts.append(f'  <circle cx="{e2_x:.1f}" cy="{e2_y:.1f}" r="4.8" fill="#0d9488" stroke="#ffffff" stroke-width="1.4"/>')
    parts.append(f'  <circle cx="{t_x:.1f}" cy="{t_y:.1f}" r="5.8" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>')

    parts.append(f'  <text x="{e1_x:.1f}" y="{e1_y - 14:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">肘上 (q₂&lt;0)</text>')
    parts.append(f'  <text x="{e2_x + 14:.1f}" y="{e2_y + 18:.1f}" font-size="12" font-weight="700" fill="#0f766e">肘下 (q₂&gt;0)</text>')
    parts.append(f'  <text x="{t_x + 12:.1f}" y="{t_y + 4:.1f}" font-size="12" font-weight="700" fill="#92400e">目标 P(x,y)</text>')

    rx0, ry0, rw, rh = 528.0, 344.0, 342.0, 118.0
    s_max, g_max = 0.50, 12.0

    def sx(s: float) -> float:
        return rx0 + (s / s_max) * rw

    def gy(g: float) -> float:
        return ry0 - (g / g_max) * rh

    for st in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        px = sx(st)
        parts.append(f'  <line x1="{px:.1f}" y1="{ry0 - rh:.1f}" x2="{px:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{px:.1f}" y="{ry0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{st:.1f}</text>')
    for gt in [0, 4, 8, 12]:
        py = gy(float(gt))
        parts.append(f'  <line x1="{rx0:.1f}" y1="{py:.1f}" x2="{rx0 + rw:.1f}" y2="{py:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{rx0 - 8:.1f}" y="{py + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{gt}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0 + rw + 10:.1f}" y2="{ry0:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0 - rh - 10:.1f}" stroke="#475569" stroke-width="1.4" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0 + rw + 14:.1f}" y="{ry0 + 4:.1f}" font-size="12" fill="#334155">σ</text>')

    sig_pinv = np.linspace(0.084, 0.50, 80)
    pinv_g = 1.0 / sig_pinv
    pts_pinv = " ".join(f"{sx(float(s)):.1f},{gy(min(float(g), g_max)):.1f}" for s, g in zip(sig_pinv, pinv_g))
    parts.append(f'  <polyline points="{pts_pinv}" fill="none" stroke="#d97706" stroke-width="2.2" stroke-dasharray="5,3"/>')

    sig_dls = np.linspace(0.0, 0.50, 100)
    lam = 0.08
    dls_g = sig_dls / (sig_dls**2 + lam**2)
    pts_dls = " ".join(f"{sx(float(s)):.1f},{gy(float(g)):.1f}" for s, g in zip(sig_dls, dls_g))
    parts.append(f'  <polyline points="{pts_dls}" fill="none" stroke="#2563eb" stroke-width="2.6"/>')

    parts.append(f'  <text x="{sx(0.15):.1f}" y="{gy(10.0):.1f}" font-size="12" font-weight="700" fill="#92400e">伪逆 1/σ → ∞</text>')
    parts.append(f'  <text x="{sx(0.19):.1f}" y="{gy(6.8):.1f}" font-size="12" font-weight="700" fill="#1e40af">DLS σ/(σ²+λ²)</text>')
    parts.append(f'  <text x="{sx(0.32):.1f}" y="{gy(2.6) - 8:.1f}" font-size="12" fill="#1e40af">有界峰值</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">σ→0 时阻尼项压低奇异增益，确保步长有界</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">串联 DH 决定 FK 建系坐标；IK 依托解析分支与 DLS 奇异阻尼稳定求解</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 5. closed_chain_and_cmm_momentum.svg
# ---------------------------------------------------------------------------
def build_closed_chain_and_cmm_svg() -> str:
    parts = _svg_header(920, 440, 460, 404)
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 五杆闭链主动速度合成 (v=J_eff q̇ₐ)</text>')

    Ax, Ay = 148.0, 114.0
    Ex, Ey = 312.0, 114.0
    Bx, By = 102.0, 210.0
    Dx, Dy = 356.0, 206.0
    Cx, Cy = 230.0, 316.0

    parts.append(f'  <line x1="{Ax - 26:.1f}" y1="{Ay:.1f}" x2="{Ex + 26:.1f}" y2="{Ey:.1f}" stroke="#475569" stroke-width="3.0"/>')
    parts.append(f'  <line x1="{Ax:.1f}" y1="{Ay:.1f}" x2="{Bx:.1f}" y2="{By:.1f}" stroke="#6d28d9" stroke-width="5.0" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{Ex:.1f}" y1="{Ey:.1f}" x2="{Dx:.1f}" y2="{Dy:.1f}" stroke="#6d28d9" stroke-width="5.0" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{Bx:.1f}" y1="{By:.1f}" x2="{Cx:.1f}" y2="{Cy:.1f}" stroke="#64748b" stroke-width="4.2" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{Dx:.1f}" y1="{Dy:.1f}" x2="{Cx:.1f}" y2="{Cy:.1f}" stroke="#64748b" stroke-width="4.2" stroke-linecap="round"/>')

    parts.append(f'  <circle cx="{Ax:.1f}" cy="{Ay:.1f}" r="7.5" fill="#6d28d9" stroke="#ffffff" stroke-width="1.8"/>')
    parts.append(f'  <circle cx="{Ex:.1f}" cy="{Ey:.1f}" r="7.5" fill="#6d28d9" stroke="#ffffff" stroke-width="1.8"/>')
    parts.append(f'  <circle cx="{Bx:.1f}" cy="{By:.1f}" r="5.5" fill="#ffffff" stroke="#475569" stroke-width="2.2"/>')
    parts.append(f'  <circle cx="{Dx:.1f}" cy="{Dy:.1f}" r="5.5" fill="#ffffff" stroke="#475569" stroke-width="2.2"/>')
    parts.append(f'  <circle cx="{Cx:.1f}" cy="{Cy:.1f}" r="7.0" fill="#d97706" stroke="#ffffff" stroke-width="1.8"/>')

    parts.append(f'  <line x1="{Cx:.1f}" y1="{Cy:.1f}" x2="{Cx + 42:.1f}" y2="{Cy + 26:.1f}" stroke="#0d9488" stroke-width="2.2" marker-end="url(#arrow-teal)"/>')
    parts.append(f'  <line x1="{Cx:.1f}" y1="{Cy:.1f}" x2="{Cx + 52:.1f}" y2="{Cy - 22:.1f}" stroke="#2563eb" stroke-width="2.2" marker-end="url(#arrow-blue)"/>')
    parts.append(f'  <line x1="{Cx:.1f}" y1="{Cy:.1f}" x2="{Cx + 76:.1f}" y2="{Cy + 4:.1f}" stroke="#d97706" stroke-width="2.8" marker-end="url(#arrow-amber)"/>')

    parts.append(f'  <text x="{Ax:.1f}" y="{Ay - 16:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">电机 ω₁</text>')
    parts.append(f'  <text x="{Ex:.1f}" y="{Ey - 16:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">电机 ω₄</text>')
    parts.append(f'  <text x="{Bx - 12:.1f}" y="{By + 4:.1f}" text-anchor="end" font-size="12" fill="#475569">被动 B</text>')
    parts.append(f'  <text x="{Dx + 12:.1f}" y="{Dy + 4:.1f}" font-size="12" fill="#475569">被动 D</text>')
    parts.append('  <text x="230" y="200" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">闭链约束</text>')
    parts.append('  <text x="230" y="220" text-anchor="middle" font-size="12" fill="#475569">Φ(qₐ, qₚ) = 0</text>')
    parts.append('  <text x="230" y="240" text-anchor="middle" font-size="12" fill="#475569">‖p_C-p_B‖² = l₂²</text>')
    parts.append(f'  <text x="{Cx - 14:.1f}" y="{Cy + 6:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#92400e">足端 C</text>')
    parts.append(f'  <text x="{Cx + 82:.1f}" y="{Cy + 8:.1f}" font-size="12" font-weight="700" fill="#92400e">v_foot</text>')
    parts.append(f'  <text x="{Cx + 42:.1f}" y="{Cy + 46:.1f}" text-anchor="middle" font-size="12" fill="#0f766e">含被动耦合项</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#334155">隐函数求导消去被动角速度，得 3×2 J_eff</text>')

    # ================= 右面板: 质心动力学与 CMM 动量矩聚合 =================
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 质心动力学 CMM：连杆动量聚合</text>')

    parts.append('  <line x1="490" y1="334" x2="886" y2="334" stroke="#475569" stroke-width="2.0"/>')
    com_x, com_y = 690.0, 194.0
    parts.append('  <rect x="604" y="174" width="172" height="36" rx="8" fill="#f5f3ff" stroke="#6d28d9" stroke-width="2.2"/>')
    parts.append('  <line x1="620" y1="210" x2="594" y2="266" stroke="#475569" stroke-width="5.0" stroke-linecap="round"/>')
    parts.append('  <line x1="594" y1="266" x2="580" y2="334" stroke="#64748b" stroke-width="4.5" stroke-linecap="round"/>')
    parts.append('  <line x1="760" y1="210" x2="786" y2="266" stroke="#475569" stroke-width="5.0" stroke-linecap="round"/>')
    parts.append('  <line x1="786" y1="266" x2="800" y2="334" stroke="#64748b" stroke-width="4.5" stroke-linecap="round"/>')

    parts.append(f'  <circle cx="{com_x:.1f}" cy="{com_y:.1f}" r="9.0" fill="#d97706" stroke="#ffffff" stroke-width="2.0"/>')
    parts.append(f'  <text x="{com_x:.1f}" y="{com_y - 26:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">总质心 p_G</text>')

    lx1, ly1 = 594.0, 266.0
    parts.append(f'  <circle cx="{lx1:.1f}" cy="{ly1:.1f}" r="5.0" fill="#0d9488"/>')
    parts.append(f'  <line x1="{com_x:.1f}" y1="{com_y:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="4,3" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="620" y="266" font-size="12" font-weight="700" fill="#0f766e">rᵢ=pᵢ-p_G</text>')

    parts.append('  <line x1="580" y1="334" x2="596" y2="280" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append('  <line x1="800" y1="334" x2="786" y2="280" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arrow-blue)"/>')
    parts.append('  <text x="556" y="302" text-anchor="end" font-size="12" font-weight="700" fill="#1e40af">F₁</text>')
    parts.append('  <text x="822" y="302" font-size="12" font-weight="700" fill="#1e40af">F₂</text>')

    parts.append('  <rect x="498" y="60" width="384" height="78" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="690" y="82" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">h_G = A_G(q)q̇ (6×18 质心动量矩阵)</text>')
    parts.append('  <text x="690" y="104" text-anchor="middle" font-size="12" fill="#0f766e">ḣ_G = [ΣFᵢ + mg ; Σ(pᵢ-p_G)×Fᵢ]</text>')
    parts.append('  <text x="690" y="126" text-anchor="middle" font-size="12" fill="#475569">内部关节力矩与重力矩成对抵消</text>')

    parts.append(f'  <line x1="{com_x + 12:.1f}" y1="{com_y:.1f}" x2="{com_x + 68:.1f}" y2="{com_y - 24:.1f}" stroke="#6d28d9" stroke-width="2.4" marker-end="url(#arrow-purple)"/>')
    parts.append(f'  <text x="{com_x + 76:.1f}" y="{com_y - 20:.1f}" font-size="12" font-weight="700" fill="#4c1d95">h_G=(P, L)</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#334155">动量聚合消除内力，衔接 NMPC 与 WBC</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">闭链隐函数 Jacobian 处理被动自由度；CMM 将整机多连杆动量浓缩至 6 维</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        FIG_DIR / "taylor_and_hessian_curvature.svg": build_taylor_and_hessian_svg(),
        FIG_DIR / "so3_manifold_exp_log.svg": build_so3_manifold_svg(),
        FIG_DIR / "chi2_and_wls_map_fusion.svg": build_chi2_and_wls_svg(),
        FIG_DIR / "dh_vs_mdh_and_2r_ik.svg": build_dh_vs_mdh_and_2r_ik_svg(),
        FIG_DIR / "closed_chain_and_cmm_momentum.svg": build_closed_chain_and_cmm_svg(),
    }
    for path, svg_text in outputs.items():
        path.write_text(svg_text + "\n", encoding="utf-8")
        ET.parse(path)
        print(f"[生成并校验通过] {path.relative_to(ROOT_DIR)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
