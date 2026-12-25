"""生成四、感知与状态估计专题的精准矢量线条图（SVG）。

生成目录: docs/assets/figures/
1. kf_covariance_and_ekf_ukf.svg          — 1D KF 高斯密度融合与 EKF/UKF 极坐标香蕉云传播对比
2. eskf_and_factor_graph_schur.svg        — ESKF 流形切空间注入重置与滑窗边缘化 Schur 补 Fill-in
3. lidar_deskew_and_contact_hysteresis.svg — LiDAR 扫描去畸变效果与四足双阈值触地迟滞滤波曲线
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


def build_kf_ekf_ukf_svg() -> str:
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：一维 GPS + IMU KF 高斯融合密度曲线 =================
    parts.append('  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 经典 KF 高斯融合 (p⁻=10.205, z=10.35 → p=10.251)</text>')
    lx0, ly0, lw, lh = 62.0, 326.0, 344.0, 224.0
    p_min, p_max, pdf_max = 9.65, 10.95, 3.15

    def px(p: float) -> float:
        return lx0 + ((p - p_min) / (p_max - p_min)) * lw

    def py(pdf: float) -> float:
        return ly0 - (pdf / pdf_max) * lh

    for pt in [9.8, 10.0, 10.2, 10.4, 10.6, 10.8]:
        gx = px(pt)
        parts.append(f'  <line x1="{gx:.1f}" y1="96" x2="{gx:.1f}" y2="{ly0:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx:.1f}" y="{ly0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#64748b">{pt:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 16:.1f}" y2="{ly0:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="84" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0 + lw + 22:.1f}" y="{ly0 + 18:.1f}" text-anchor="middle" font-size="12" fill="#334155">p (m)</text>')
    parts.append(f'  <text x="{lx0 + 8:.1f}" y="82" font-size="12" fill="#334155">密度</text>')

    def gauss_poly(mu: float, var: float) -> str:
        sig = math.sqrt(var)
        pts = []
        for i in range(101):
            pv = p_min + (p_max - p_min) * (i / 100.0)
            val = math.exp(-0.5 * ((pv - mu) / sig) ** 2) / (math.sqrt(2.0 * math.pi) * sig)
            pts.append(f"{px(pv):.1f},{py(val):.1f}")
        return " ".join(pts)

    # 先验 (0.0413)、GPS测量 (0.09)、后验 (0.02831)
    parts.append(f'  <polyline points="{gauss_poly(10.205, 0.0413)}" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4"/>')
    parts.append(f'  <polyline points="{gauss_poly(10.35, 0.09)}" fill="none" stroke="#d97706" stroke-width="2.2"/>')
    parts.append(f'  <polyline points="{gauss_poly(10.2506, 0.02831)}" fill="none" stroke="#0d9488" stroke-width="2.8"/>')

    # 均值竖直虚线
    for mu_v, col in [(10.205, "#2563eb"), (10.35, "#d97706"), (10.2506, "#0d9488")]:
        parts.append(f'  <line x1="{px(mu_v):.1f}" y1="{ly0:.1f}" x2="{px(mu_v):.1f}" y2="{py(1.0):.1f}" stroke="{col}" stroke-width="1.2" stroke-dasharray="3,3"/>')

    # 图例 (放在顶部空白处，曲线峰值最高 y≈157，完全不交叉)
    parts.append('  <line x1="82" y1="96" x2="108" y2="96" stroke="#2563eb" stroke-width="2.2" stroke-dasharray="6,4"/>')
    parts.append('  <text x="114" y="100" font-size="12" font-weight="600" fill="#2563eb">先验 (P⁻=0.0413)</text>')
    parts.append('  <line x1="82" y1="118" x2="108" y2="118" stroke="#d97706" stroke-width="2.2"/>')
    parts.append('  <text x="114" y="122" font-size="12" font-weight="600" fill="#d97706">GPS 测量 (R=0.090)</text>')
    parts.append('  <line x1="82" y1="140" x2="108" y2="140" stroke="#0d9488" stroke-width="2.8"/>')
    parts.append('  <text x="114" y="144" font-size="12" font-weight="700" fill="#0d9488">后验融合 (P=0.0283)</text>')

    parts.append('  <text x="232" y="388" text-anchor="middle" font-size="12" fill="#334155">融合后方差 (0.0283) 严格小于先验与测量各自方差</text>')

    # ================= 右面板：极坐标到直角坐标非线性变换 EKF vs UKF =================
    parts.append('  <text x="688" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 非线性极坐标变换: EKF 切线 vs UKF Sigma 点</text>')
    rx0 = 688.0
    sc_x, sc_y = 148.0, 240.0
    y_base = 1.48

    def c2px(xv: float, yv: float) -> tuple[float, float]:
        return rx0 + sc_x * xv, 322.0 - sc_y * (yv - y_base)

    # x, y 辅助网格线
    for xv in [-0.8, -0.4, 0.0, 0.4, 0.8]:
        gx, _ = c2px(xv, y_base)
        parts.append(f'  <line x1="{gx:.1f}" y1="88" x2="{gx:.1f}" y2="322" stroke="#e2e8f0" stroke-width="1.0"/>')
    for yv in [1.6, 1.8, 2.0, 2.2]:
        _, gy = c2px(0.0, yv)
        parts.append(f'  <line x1="508" y1="{gy:.1f}" x2="868" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="502" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{yv:.1f}</text>')

    # 弯曲弧带 Monte Carlo 样本点 (固定随机种子保证确定性 SVG)
    rng = np.random.default_rng(42)
    r_samp = rng.normal(2.0, 0.05, size=140)
    th_samp = rng.normal(math.pi / 2.0, 0.25, size=140)
    for rs, ts in zip(r_samp, th_samp):
        sx, sy = c2px(float(rs * math.cos(ts)), float(rs * math.sin(ts)))
        if 508 <= sx <= 868 and 88 <= sy <= 322:
            parts.append(f'  <circle cx="{sx:.1f}" cy="{sy:.1f}" r="2.2" fill="#94a3b8" fill-opacity="0.45"/>')

    # EKF 一阶均值 [0, 2.0] 与椭圆 (std_x = 2.0*0.25 = 0.5, std_y = 0.05)
    ekf_c = c2px(0.0, 2.0)
    parts.append(f'  <ellipse cx="{ekf_c[0]:.1f}" cy="{ekf_c[1]:.1f}" rx="{0.5 * 2 * sc_x:.1f}" ry="{0.05 * 2 * sc_y:.1f}" fill="none" stroke="#dc2626" stroke-width="1.9" stroke-dasharray="5,4"/>')
    parts.append(f'  <circle cx="{ekf_c[0]:.1f}" cy="{ekf_c[1]:.1f}" r="5.2" fill="#dc2626" stroke="#ffffff" stroke-width="1.4"/>')
    parts.append(f'  <line x1="{ekf_c[0] + 4:.1f}" y1="{ekf_c[1] - 4:.1f}" x2="{ekf_c[0] + 20:.1f}" y2="118" stroke="#dc2626" stroke-width="1.2"/>')
    parts.append(f'  <text x="{ekf_c[0] + 24:.1f}" y="114" font-size="12" font-weight="700" fill="#dc2626">EKF 均值 (0, 2.000) 偏高</text>')

    # UKF 5 个 Sigma 点 (alpha=0.5, scale=sqrt(0.5))
    scale_ut = math.sqrt(0.5)
    sigma_polar = [
        (2.0, math.pi / 2.0),
        (2.0 + scale_ut * 0.05, math.pi / 2.0),
        (2.0 - scale_ut * 0.05, math.pi / 2.0),
        (2.0, math.pi / 2.0 + scale_ut * 0.25),
        (2.0, math.pi / 2.0 - scale_ut * 0.25),
    ]
    for rp, tp in sigma_polar:
        sp = c2px(rp * math.cos(tp), rp * math.sin(tp))
        parts.append(f'  <circle cx="{sp[0]:.1f}" cy="{sp[1]:.1f}" r="4.0" fill="#f59e0b" stroke="#0f172a" stroke-width="1.3"/>')

    # UKF 均值与精确均值 (1.9377 vs 1.9385)
    ukf_c = c2px(0.0, 1.93766)
    parts.append(f'  <ellipse cx="{ukf_c[0]:.1f}" cy="{ukf_c[1]:.1f}" rx="{math.sqrt(0.2474) * 2 * sc_x:.1f}" ry="{math.sqrt(0.01124) * 2 * sc_y:.1f}" fill="none" stroke="#2563eb" stroke-width="2.2"/>')
    parts.append(f'  <circle cx="{ukf_c[0]:.1f}" cy="{ukf_c[1]:.1f}" r="5.2" fill="#2563eb" stroke="#ffffff" stroke-width="1.4"/>')
    parts.append(f'  <line x1="{ukf_c[0] + 4:.1f}" y1="{ukf_c[1] + 5:.1f}" x2="{ukf_c[0] + 16:.1f}" y2="294" stroke="#2563eb" stroke-width="1.2"/>')
    parts.append(f'  <text x="{ukf_c[0] + 20:.1f}" y="298" font-size="12" font-weight="700" fill="#2563eb">UKF 均值 (0, 1.938) ≈ 精确均值</text>')
    parts.append('  <text x="512" y="96" font-size="12" font-weight="600" fill="#b45309">橙点: 5 个 Sigma 采样点</text>')

    parts.append('  <text x="688" y="366" text-anchor="middle" font-size="12" fill="#334155">角不确定性大时分布呈弯曲弧带；EKF 停在切线 2.0 产生均值偏差</text>')
    parts.append('  <text x="688" y="388" text-anchor="middle" font-size="12" fill="#475569">UKF 传播 Sigma 点自动捕获二阶弯曲，无需手工推导 Jacobian</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" fill="#334155">总结：线性高斯融合严格压低后验方差；强非线性极坐标分布下 UKF 经确定性采样捕获真实均值偏移</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_eskf_schur_svg() -> str:
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：ESKF 名义流形、切空间局部误差与注入重置 =================
    parts.append('  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. ESKF 流形预测、误差注入与切空间重置</text>')

    # 流形球弧线 (表示单位四元数 / SO(3) 非线性流形)
    parts.append('  <path d="M 56 266 Q 230 132 414 276" fill="none" stroke="#1e293b" stroke-width="2.8"/>')
    parts.append('  <text x="86" y="286" font-size="12" font-weight="700" fill="#1e293b">SO(3) 非线性姿态流形</text>')

    # 名义预测姿态 q_nom^- (位于曲线左侧高处) 与切线平面
    q_m = (158.0, 207.0)
    parts.append('  <line x1="72" y1="246" x2="286" y2="150" stroke="#2563eb" stroke-width="1.8" stroke-dasharray="5,4"/>')
    parts.append('  <text x="284" y="138" text-anchor="end" font-size="12" font-weight="600" fill="#2563eb">旧误差切空间 δθ ∈ R³</text>')

    # 估计误差矢量 delta_theta_hat
    err_tip = (234.0, 173.0)
    parts.append(f'  <line x1="{q_m[0]:.1f}" y1="{q_m[1]:.1f}" x2="{err_tip[0]:.1f}" y2="{err_tip[1]:.1f}" stroke="#dc2626" stroke-width="2.6" marker-end="url(#arrow-red)"/>')
    parts.append('  <text x="192" y="171" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">K·y = δθ_hat</text>')

    # 新名义状态 q^+
    q_p = (260.0, 204.0)
    parts.append(f'  <path d="M {err_tip[0]:.1f} {err_tip[1]:.1f} Q 254 184 {q_p[0]:.1f} {q_p[1]:.1f}" fill="none" stroke="#0d9488" stroke-width="2.4" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="266" y="174" font-size="12" font-weight="700" fill="#0d9488">右乘注入 δq(δθ)</text>')

    # 新切线在 q_p 处
    parts.append('  <line x1="200" y1="194" x2="382" y2="225" stroke="#0d9488" stroke-width="1.8" stroke-dasharray="5,4"/>')
    parts.append('  <text x="440" y="208" text-anchor="end" font-size="12" font-weight="600" fill="#0d9488">重置新切空间 (δθ_hat ← 0)</text>')

    parts.append(f'  <circle cx="{q_m[0]:.1f}" cy="{q_m[1]:.1f}" r="5.5" fill="#2563eb" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <circle cx="{q_p[0]:.1f}" cy="{q_p[1]:.1f}" r="5.8" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{q_m[0] - 8:.1f}" y="{q_m[1] + 22:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">q_nom⁻</text>')
    parts.append(f'  <text x="{q_p[0] + 6:.1f}" y="{q_p[1] + 48:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0d9488">q_nom⁺ = q_nom⁻ ⊗ δq</text>')
    parts.append(f'  <line x1="{q_p[0]:.1f}" y1="{q_p[1] + 6:.1f}" x2="{q_p[0]:.1f}" y2="{q_p[1] + 32:.1f}" stroke="#0d9488" stroke-width="1.2"/>')

    # 重置框提示
    parts.append('  <rect x="44" y="302" width="376" height="56" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>')
    parts.append('  <text x="232" y="324" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">重置: δx_hat ← 0 且 P_reset = Γ P_upd Γᵀ (绝不清零!)</text>')
    parts.append('  <text x="232" y="346" text-anchor="middle" font-size="12" fill="#475569">名义 16 分量存四元数；误差 15 维用无冗余 δθ ∈ R³</text>')
    parts.append('  <text x="232" y="388" text-anchor="middle" font-size="12" fill="#334155">将非线性积分与局部线性协方差传播彻底解耦</text>')

    # ================= 右面板：滑窗边缘化与 Schur 补 Fill-in =================
    parts.append('  <text x="688" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 滑动窗口边缘化 (Schur 补与 Fill-in 耦合)</text>')

    # 上部：边缘化前因子图 x0 -- x1 -- x2 (plus prior on x0 & loop/factor from x0 to x2)
    parts.append('  <text x="688" y="64" text-anchor="middle" font-size="12.5" font-weight="700" fill="#475569">边缘化前：旧变量 x₀ 分别约束保留变量 x₁, x₂</text>')
    nodes_top = [(538, 120, "x₀", "#dc2626"), (688, 120, "x₁", "#2563eb"), (838, 120, "x₂", "#2563eb")]
    parts.append('  <line x1="538" y1="120" x2="688" y2="120" stroke="#64748b" stroke-width="2.2"/>')
    parts.append('  <line x1="688" y1="120" x2="838" y2="120" stroke="#64748b" stroke-width="2.2"/>')
    parts.append('  <path d="M 538 120 Q 688 170 838 120" fill="none" stroke="#64748b" stroke-width="2.0" stroke-dasharray="5,3"/>')
    parts.append('  <text x="688" y="160" text-anchor="middle" font-size="12" fill="#64748b">共同特征 / IMU 共视因子</text>')

    for nx, ny, lbl, col in nodes_top:
        parts.append(f'  <circle cx="{nx}" cy="{ny}" r="18" fill="#ffffff" stroke="{col}" stroke-width="2.4"/>')
        parts.append(f'  <text x="{nx}" y="{ny + 5}" text-anchor="middle" font-size="13" font-weight="700" fill="{col}">{lbl}</text>')
    parts.append('  <text x="538" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">待删 (x_m)</text>')
    parts.append('  <text x="763" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#2563eb">保留变量 (x_r)</text>')

    # 向下转换箭头置左、公式居中不越界
    parts.append('  <line x1="500" y1="174" x2="500" y2="206" stroke="#0d9488" stroke-width="2.6" marker-end="url(#arrow-teal)"/>')
    parts.append('  <text x="512" y="195" text-anchor="start" font-size="12" font-weight="700" fill="#0d9488">Schur 补: H_prior = H_rr - H_rm H_mm⁻¹ H_mr</text>')

    # 下部：边缘化后 x0 消失，但 x1 与 x2 之间产生稠密 Fill-in 先验因子，引入新 x3
    parts.append('  <text x="688" y="228" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0d9488">边缘化后：x₀ 信息浓缩为 (x₁, x₂) 间的稠密 Fill-in 先验</text>')

    parts.append('  <path d="M 568 280 Q 653 318 738 280" fill="none" stroke="#d97706" stroke-width="2.6"/>')
    parts.append('  <line x1="568" y1="280" x2="738" y2="280" stroke="#64748b" stroke-width="2.2"/>')
    parts.append('  <line x1="738" y1="280" x2="848" y2="280" stroke="#64748b" stroke-width="2.2"/>')
    parts.append('  <text x="653" y="322" text-anchor="middle" font-size="12" font-weight="700" fill="#b45309">新增 Fill-in 交叉先验耦合</text>')

    for nx, ny, lbl, col in [(568, 280, "x₁", "#2563eb"), (738, 280, "x₂", "#2563eb"), (848, 280, "x₃", "#0d9488")]:
        parts.append(f'  <circle cx="{nx}" cy="{ny}" r="18" fill="#ffffff" stroke="{col}" stroke-width="2.4"/>')
        parts.append(f'  <text x="{nx}" y="{ny + 5}" text-anchor="middle" font-size="13" font-weight="700" fill="{col}">{lbl}</text>')
    parts.append('  <text x="848" y="250" text-anchor="middle" font-size="12" font-weight="700" fill="#0d9488">新帧</text>')

    parts.append('  <text x="688" y="366" text-anchor="middle" font-size="12" fill="#334155">示例: x₀~N(0,0.01) 且 x₁-x₀=1(σ²=0.04) ⇒ x₁~N(1, 0.05)</text>')
    parts.append('  <text x="688" y="388" text-anchor="middle" font-size="12" fill="#475569">边缘化 ≠ 直接删除 (直接删除会丢失 x₀ 的历史统计约束)</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" fill="#334155">总结：ESKF 靠 Γ 重置对齐切空间协方差；滑窗后端靠 Schur 补保留历史观测信息</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_deskew_contact_svg() -> str:
    parts = _svg_header(920, 440)
    parts.append('  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>')

    # ================= 左面板：LiDAR 运动畸变 vs 去畸变 Deskew (真实 SE(2) 刚体变换) =================
    parts.append('  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. 转弯 LiDAR 扫描畸变与逐点时间 Deskew</text>')

    # 真实墙面位于 L(t_e) 下 x = 10.0 m，按扫描时段 tau in [0, 1] 扫描墙上四点
    # 定义世界坐标即 L(t_e) 参考坐标，因此 T_WL(t_e) = I
    def se2_mat(x: float, y: float, th: float) -> np.ndarray:
        c, s = math.cos(th), math.sin(th)
        return np.array([[c, -s, x], [s, c, y], [0.0, 0.0, 1.0]], dtype=float)

    def map_l(xw: float, yw: float) -> tuple[float, float]:
        # xw in [-1.4, 11.2] -> [48, 396], yw in [-3.4, 3.8] -> [302, 78]
        px = 48.0 + ((xw + 1.4) / 12.6) * 348.0
        py = 302.0 - ((yw + 3.4) / 7.2) * 224.0
        return px, py

    T_WL_te = se2_mat(0.0, 0.0, 0.0)
    T_WL_te_inv = np.linalg.inv(T_WL_te)

    # 传感器随 tau in [0, 1] 运动并转弯: 从 (0, +0.9, -0.22 rad) 行进至 (0, 0, 0)
    taus_traj = np.linspace(0.0, 1.0, 25)
    traj_pts = []
    for tau in taus_traj:
        xt = -0.6 * (1.0 - tau)
        yt = 0.9 * (1.0 - tau) ** 1.15
        tht = -0.22 * (1.0 - tau)
        traj_pts.append(map_l(xt, yt))
    traj_poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in traj_pts)

    # 真实垂直墙面 x = 9.5 m
    wall_top = map_l(9.5, 2.8)
    wall_bot = map_l(9.5, -2.5)
    parts.append(f'  <line x1="{wall_top[0]:.1f}" y1="{wall_top[1]:.1f}" x2="{wall_bot[0]:.1f}" y2="{wall_bot[1]:.1f}" stroke="#1e293b" stroke-width="3.4"/>')
    parts.append(f'  <text x="{wall_top[0] + 10:.1f}" y="{wall_top[1] + 14:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#1e293b">真实墙面</text>')

    # 绘制传感器移动轨迹
    parts.append(f'  <polyline points="{traj_poly}" fill="none" stroke="#2563eb" stroke-width="2.5" marker-end="url(#arrow-blue)"/>')
    p0_px = traj_pts[0]
    pe_px = traj_pts[-1]
    parts.append(f'  <circle cx="{p0_px[0]:.1f}" cy="{p0_px[1]:.1f}" r="5.0" fill="#ffffff" stroke="#2563eb" stroke-width="2.0"/>')
    parts.append(f'  <circle cx="{pe_px[0]:.1f}" cy="{pe_px[1]:.1f}" r="5.5" fill="#2563eb" stroke="#0f172a" stroke-width="1.5"/>')
    parts.append(f'  <text x="{p0_px[0] + 10:.1f}" y="{p0_px[1] - 10:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#2563eb">t₀ 起点</text>')
    parts.append(f'  <text x="{pe_px[0] + 10:.1f}" y="{pe_px[1] + 22:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#2563eb">tₑ 扫描结束</text>')

    # 采样点 (tau = 0.0, 0.33, 0.67, 1.0)
    sample_taus = [0.0, 0.33, 0.67, 1.0]
    wall_ys = [1.8, 0.6, -0.6, -1.8]
    raw_px_pts = []
    deskew_px_pts = []
    for tau, y_w in zip(sample_taus, wall_ys):
        xt = -0.6 * (1.0 - tau)
        yt = 0.9 * (1.0 - tau) ** 1.15
        tht = -0.22 * (1.0 - tau)
        T_WL_ti = se2_mat(xt, yt, tht)
        p_w_hom = np.array([9.5, y_w, 1.0], dtype=float)
        # 在采样时刻雷达系测得的原始点坐标 p_Li = T_WL(t_i)^-1 p_W
        p_Li = np.linalg.inv(T_WL_ti) @ p_w_hom
        # 刚体去畸变: p_Le = T_WL(t_e)^-1 T_WL(t_i) p_Li
        p_Le = T_WL_te_inv @ T_WL_ti @ p_Li

        raw_px = map_l(float(p_Li[0]), float(p_Li[1]))
        des_px = map_l(float(p_Le[0]), float(p_Le[1]))
        src_px = map_l(xt, yt)
        raw_px_pts.append(raw_px)
        deskew_px_pts.append(des_px)
        parts.append(f'  <line x1="{src_px[0]:.1f}" y1="{src_px[1]:.1f}" x2="{des_px[0]:.1f}" y2="{des_px[1]:.1f}" stroke="#cbd5e1" stroke-width="1.1" stroke-dasharray="3,3"/>')

    # 未去畸变原始测量在结束帧系下呈现的弯曲/倾斜重影曲线
    raw_poly_pts = []
    for tau_c in np.linspace(0.0, 1.0, 19):
        y_wc = 1.8 - 3.6 * tau_c
        xt = -0.6 * (1.0 - tau_c)
        yt = 0.9 * (1.0 - tau_c) ** 1.15
        tht = -0.22 * (1.0 - tau_c)
        T_WL_ti = se2_mat(xt, yt, tht)
        p_Li = np.linalg.inv(T_WL_ti) @ np.array([9.5, y_wc, 1.0])
        rp = map_l(float(p_Li[0]), float(p_Li[1]))
        raw_poly_pts.append(f"{rp[0]:.1f},{rp[1]:.1f}")
    parts.append(f'  <polyline points="{" ".join(raw_poly_pts)}" fill="none" stroke="#dc2626" stroke-width="2.6" stroke-dasharray="6,4"/>')
    for rx, ry in raw_px_pts:
        parts.append(f'  <circle cx="{rx:.1f}" cy="{ry:.1f}" r="4.2" fill="#dc2626"/>')
    parts.append(f'  <text x="{raw_px_pts[0][0] - 12:.1f}" y="{raw_px_pts[0][1] + 4:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#dc2626">未去畸变: 倾斜弯曲</text>')

    for dx, dy in deskew_px_pts:
        parts.append(f'  <circle cx="{dx:.1f}" cy="{dy:.1f}" r="4.6" fill="#0d9488" stroke="#ffffff" stroke-width="1.3"/>')
    parts.append(f'  <text x="{wall_top[0] + 10:.1f}" y="206" font-size="12" font-weight="700" fill="#0d9488">去畸变后</text>')
    parts.append(f'  <text x="{wall_top[0] + 10:.1f}" y="224" font-size="12" fill="#0f766e">点云重合</text>')
    parts.append(f'  <text x="{wall_top[0] + 10:.1f}" y="242" font-size="12" fill="#0f766e">直立墙面</text>')

    parts.append('  <rect x="44" y="322" width="376" height="36" rx="7" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>')
    parts.append('  <text x="232" y="345" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">p_Le = T_WL(tₑ)⁻¹ · T_WL(tᵢ) · p_Li  (tᵢ = t_base + Δtᵢ)</text>')
    parts.append('  <text x="232" y="388" text-anchor="middle" font-size="12" fill="#334155">ω=1 rad/s 错位 20 ms 时，10 m 处墙面可扭曲 ~0.2 m</text>')

    # ================= 右面板：四足触地双阈值迟滞与连续支撑权重 =================
    parts.append('  <text x="688" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 四足触地迟滞判定 (0.70/0.30) 与支撑权重 w(t)</text>')
    gx0, gy0, gw, gh = 516.0, 326.0, 344.0, 224.0

    def tx(t: float) -> float:
        return gx0 + (t / 1.0) * gw

    def vy(v: float) -> float:
        return gy0 - v * gh

    for vt in [0.0, 0.30, 0.70, 1.0]:
        yy = vy(vt)
        parts.append(f'  <line x1="{gx0:.1f}" y1="{yy:.1f}" x2="{gx0 + gw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1.0"/>')
        parts.append(f'  <text x="{gx0 - 6:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="12" fill="#64748b">{vt:.2f}</text>')

    parts.append(f'  <line x1="{gx0:.1f}" y1="{vy(0.70):.1f}" x2="{gx0 + gw:.1f}" y2="{vy(0.70):.1f}" stroke="#0d9488" stroke-width="1.5" stroke-dasharray="5,4"/>')
    parts.append(f'  <line x1="{gx0:.1f}" y1="{vy(0.30):.1f}" x2="{gx0 + gw:.1f}" y2="{vy(0.30):.1f}" stroke="#dc2626" stroke-width="1.5" stroke-dasharray="5,4"/>')
    parts.append(f'  <text x="{gx0 + gw - 4:.1f}" y="{vy(0.70) + 18:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#0d9488">触地阈值 0.70 (5 ms)</text>')
    parts.append(f'  <text x="{gx0 + 8:.1f}" y="{vy(0.30) + 18:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#dc2626">离地阈值 0.30 (20 ms)</text>')

    parts.append(f'  <line x1="{gx0:.1f}" y1="{gy0:.1f}" x2="{gx0 + gw + 14:.1f}" y2="{gy0:.1f}" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{gx0:.1f}" y1="{gy0:.1f}" x2="{gx0:.1f}" y2="86" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{gx0 + gw + 6:.1f}" y="{gy0 + 20:.1f}" text-anchor="middle" font-size="12" fill="#334155">时间 t</text>')

    t_vals = np.linspace(0.0, 1.0, 121)
    c_vals = np.zeros_like(t_vals)
    for idx, t in enumerate(t_vals):
        if t < 0.16:
            c_vals[idx] = 0.04 + 0.03 * math.sin(45 * t)
        elif t < 0.23:
            c_vals[idx] = 0.04 + 0.88 * ((t - 0.16) / 0.07)
        elif t < 0.66:
            dip = -0.34 * math.exp(-((t - 0.46) / 0.045) ** 2)
            c_vals[idx] = 0.86 + 0.04 * math.sin(38 * t) + dip
        elif t < 0.74:
            c_vals[idx] = 0.86 - 0.78 * ((t - 0.66) / 0.08)
        else:
            bump = 0.36 * math.exp(-((t - 0.88) / 0.035) ** 2)
            c_vals[idx] = 0.05 + bump
        c_vals[idx] = max(0.0, min(1.0, c_vals[idx]))

    w_vals = np.zeros_like(t_vals)
    dt_step = 0.5 / len(t_vals)
    aw = dt_step / (0.015 + dt_step)
    for idx in range(len(t_vals)):
        prev = w_vals[idx - 1] if idx > 0 else 0.0
        w_vals[idx] = aw * c_vals[idx] + (1.0 - aw) * prev

    t_on, t_off = 0.215, 0.718
    parts.append(f'  <rect x="{tx(t_on):.1f}" y="{vy(1.0):.1f}" width="{tx(t_off) - tx(t_on):.1f}" height="{gh:.1f}" fill="#0d9488" fill-opacity="0.09"/>')
    parts.append(f'  <text x="{0.5 * (tx(t_on) + tx(t_off)) + 28:.1f}" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">布尔支撑态 (抗中段抖动误切摆动)</text>')

    c_poly = " ".join(f"{tx(float(t)):.1f},{vy(float(c)):.1f}" for t, c in zip(t_vals, c_vals))
    w_poly = " ".join(f"{tx(float(t)):.1f},{vy(float(w)):.1f}" for t, w in zip(t_vals, w_vals))
    parts.append(f'  <polyline points="{c_poly}" fill="none" stroke="#94a3b8" stroke-width="1.8"/>')
    parts.append(f'  <polyline points="{w_poly}" fill="none" stroke="#2563eb" stroke-width="2.8"/>')

    # 图例放入顶部左侧空白区，避开曲线与门限文字
    parts.append('  <line x1="522" y1="126" x2="546" y2="126" stroke="#94a3b8" stroke-width="2.0"/>')
    parts.append('  <text x="552" y="130" font-size="12" fill="#475569">置信度 c(t)</text>')
    parts.append('  <line x1="522" y1="150" x2="546" y2="150" stroke="#2563eb" stroke-width="2.8"/>')
    parts.append('  <text x="552" y="154" font-size="12" font-weight="700" fill="#2563eb">支撑权重 w(t)</text>')

    parts.append('  <text x="688" y="368" text-anchor="middle" font-size="12" fill="#334155">布尔接触态供里程计；连续权重 wᵢ 供足力与 PD 平滑插值</text>')
    parts.append('  <text x="688" y="388" text-anchor="middle" font-size="12" fill="#475569">α_w = Δt / (0.015 + Δt)，防止触地切换瞬间力矩突变冲击</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" fill="#334155">总结：前端靠逐点时间戳与 IMU 刚体反投影消除扫描畸变；足式底层靠迟滞阈值与低通权重平滑触地切换</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        FIG_DIR / "kf_covariance_and_ekf_ukf.svg": build_kf_ekf_ukf_svg(),
        FIG_DIR / "eskf_and_factor_graph_schur.svg": build_eskf_schur_svg(),
        FIG_DIR / "lidar_deskew_and_contact_hysteresis.svg": build_deskew_contact_svg(),
    }
    for path, svg_text in outputs.items():
        path.write_text(svg_text + "\n", encoding="utf-8")
        ET.parse(path)
        print(f"[生成并校验通过] {path.relative_to(ROOT_DIR)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
