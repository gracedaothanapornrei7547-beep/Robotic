"""Generate all 10 high-readability, layout-audited SVG figures for Chapter 8.

Standards enforced:
- Canvas width: 920px (matches docs/stylesheets/extra.css max-width)
- Outer card: rx=12, fill=#f8fafc, stroke=#cbd5e1
- Inner plot panels: rx=8, fill=#ffffff, stroke=#e2e8f0
- All <text> elements have explicit font-size >= 12px
- Zero overlapping text bounding boxes, zero out-of-bounds text, zero divider crossings
- All curves and trajectories computed via NumPy from the exact Chapter 8 parameters
"""

from pathlib import Path
import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "assets" / "figures"

FONT_FAMILY = "'Inter', 'Noto Sans SC', 'Microsoft YaHei', sans-serif"

C_BG = "#f8fafc"
C_BORDER = "#cbd5e1"
C_PANEL = "#ffffff"
C_PANEL_BORDER = "#e2e8f0"
C_GRID = "#e2e8f0"
C_AXIS = "#64748b"
C_TEXT = "#0f172a"
C_SUBTEXT = "#334155"
C_MUTED = "#64748b"

C_INDIGO = "#6d28d9"
C_INDIGO_BG = "#f5f3ff"
C_INDIGO_DARK = "#4c1d95"

C_TEAL = "#0d9488"
C_TEAL_BG = "#f0fdfa"
C_TEAL_DARK = "#0f766e"

C_BLUE = "#2563eb"
C_BLUE_BG = "#eff6ff"
C_BLUE_DARK = "#1e40af"

C_AMBER = "#d97706"
C_AMBER_BG = "#fef3c7"
C_AMBER_DARK = "#92400e"

C_RED = "#dc2626"
C_RED_BG = "#fef2f2"
C_RED_DARK = "#991b1b"


def esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def svg_header(w: int, h: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: {FONT_FAMILY};">',
        "  <defs>",
        '    <marker id="arr-indigo" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_INDIGO}"/>',
        "    </marker>",
        '    <marker id="arr-teal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_TEAL}"/>',
        "    </marker>",
        '    <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_BLUE}"/>',
        "    </marker>",
        '    <marker id="arr-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">',
        f'      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{C_RED}"/>',
        "    </marker>",
        "  </defs>",
        f'  <rect x="2" y="2" width="{w - 4}" height="{h - 4}" rx="12" fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1.5"/>',
        f'  <text x="26" y="34" font-size="16" font-weight="700" fill="{C_TEXT}">{esc(title)}</text>',
        f'  <text x="26" y="54" font-size="12" fill="{C_MUTED}">{esc(subtitle)}</text>',
    ]


def takeaway_bar(y: int, w: int, label: str, text: str, bg: str = C_INDIGO_BG, stroke: str = "#ddd6fe", fg: str = C_INDIGO_DARK) -> list[str]:
    return [
        f'  <rect x="24" y="{y}" width="{w - 48}" height="34" rx="7" fill="{bg}" stroke="{stroke}" stroke-width="1"/>',
        f'  <text x="38" y="{y + 21}" font-size="12" font-weight="700" fill="{fg}">{esc(label)}</text>',
        f'  <text x="148" y="{y + 21}" font-size="12" fill="{C_SUBTEXT}">{esc(text)}</text>',
    ]


def polyline_pts(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def gen_pmsm_envelope() -> str:
    W, H = 920, 420
    s = svg_header(
        W, H,
        "PMSM / QDD 关节力矩-转速包络与一阶热模型约束",
        "Go2 级参数：Vdc=28V, p=21, ψf=4.5mWb, Lq=120μH, Imax=40A, N=6.33, Req=0.15Ω, Rth=2.5K/W, Cth=40J/K"
    )

    lx, ly, lw, lh = 24, 70, 426, 290
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(a) 关节输出力矩-转速包络 (τj - ωj)</text>')

    px0, py0, pw, ph = lx + 56, ly + 42, 344, 198
    w_max, t_max = 30.0, 40.0

    def map_l(w_val, t_val):
        return px0 + (w_val / w_max) * pw, py0 + ph - (t_val / t_max) * ph

    for w_tick in [0, 6, 12, 18, 24, 30]:
        gx, _ = map_l(w_tick, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{w_tick}</text>')
    for t_tick in [0, 10, 20, 30, 40]:
        _, gy = map_l(0, t_tick)
        s.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{px0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{t_tick}</text>')

    s.append(f'  <line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">关节角速度 ωj (rad/s)</text>')
    s.append(f'  <text x="{lx + 18}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}" transform="rotate(-90 {lx + 18} {py0 + ph / 2:.1f})">力矩 τj (N·m)</text>')

    Vdc, p, psi_f, Lq, I_max, N = 28.0, 21, 0.0045, 120e-6, 40.0, 6.33
    V_max = Vdc / np.sqrt(3.0)
    Kt = 1.5 * p * psi_f
    w_grid = np.linspace(0.0, 27.02, 200)
    t_env = []
    for wj in w_grid:
        we = p * N * wj
        if we < 1e-6:
            iq = I_max
        else:
            val = V_max**2 - (we * psi_f) ** 2
            iq = np.sqrt(max(val, 0.0)) / (we * Lq)
            iq = min(I_max, iq)
        t_env.append(N * Kt * iq)
    t_env = np.array(t_env)

    xs_l, ys_l = map_l(w_grid, t_env)
    x_zero, y_zero = map_l(0.0, 0.0)
    x_end, y_end = map_l(27.02, 0.0)
    poly_pts = f"{x_zero:.1f},{y_zero:.1f} " + polyline_pts(xs_l, ys_l) + f" {x_end:.1f},{y_end:.1f}"
    s.append(f'  <polygon points="{poly_pts}" fill="{C_INDIGO_BG}" opacity="0.85"/>')
    s.append(f'  <polyline points="{polyline_pts(xs_l, ys_l)}" fill="none" stroke="{C_INDIGO}" stroke-width="2.6"/>')

    _, y_cont = map_l(0, 11.35)
    x_cont_end, _ = map_l(26.1, 11.35)
    s.append(f'  <line x1="{px0}" y1="{y_cont:.1f}" x2="{x_cont_end:.1f}" y2="{y_cont:.1f}" stroke="{C_TEAL}" stroke-width="2" stroke-dasharray="6,4"/>')
    s.append(f'  <text x="{px0 + 8}" y="{y_cont - 6:.1f}" font-size="12" font-weight="600" fill="{C_TEAL_DARK}">连续热限 11.35 N·m</text>')

    x_base, y_peak = map_l(18.48, 35.89)
    s.append(f'  <line x1="{x_base:.1f}" y1="{y_peak:.1f}" x2="{x_base:.1f}" y2="{py0 + ph}" stroke="{C_AMBER}" stroke-width="1.4" stroke-dasharray="4,4"/>')
    s.append(f'  <circle cx="{x_base:.1f}" cy="{y_peak:.1f}" r="4.5" fill="{C_INDIGO}"/>')
    s.append(f'  <text x="{px0 + 8}" y="{y_peak - 5:.1f}" font-size="12" font-weight="600" fill="{C_INDIGO_DARK}">峰值 35.89 N·m (ωbase=18.48)</text>')

    x_24, y_24 = map_l(24.0, 17.42)
    s.append(f'  <circle cx="{x_24:.1f}" cy="{y_24:.1f}" r="5" fill="{C_RED}"/>')
    s.append(f'  <rect x="{x_24 - 138:.1f}" y="{y_24 - 18:.1f}" width="128" height="36" rx="5" fill="{C_RED_BG}" stroke="#fecaca" stroke-width="1"/>')
    s.append(f'  <text x="{x_24 - 132:.1f}" y="{y_24 - 3:.1f}" font-size="12" font-weight="700" fill="{C_RED_DARK}">24 rad/s 折损</text>')
    s.append(f'  <text x="{x_24 - 132:.1f}" y="{y_24 + 13:.1f}" font-size="12" fill="{C_RED_DARK}">17.42 N·m (48.5%)</text>')

    rx, ry, rw, rh = 470, 70, 426, 290
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(b) 一阶 RC 绕组温升曲线 (τth = 100 s)</text>')

    qx0, qy0, qw, qh = rx + 56, ry + 42, 344, 198
    t_end, dT_max_plot = 120.0, 80.0

    def map_r(t_val, dT_val):
        return qx0 + (t_val / t_end) * qw, qy0 + qh - (dT_val / dT_max_plot) * qh

    for t_tick in [0, 30, 60, 90, 120]:
        gx, _ = map_r(t_tick, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{qy0}" x2="{gx:.1f}" y2="{qy0 + qh}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{qy0 + qh + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{t_tick}</text>')
    for dT_tick in [0, 20, 40, 60, 80]:
        _, gy = map_r(0, dT_tick)
        s.append(f'  <line x1="{qx0}" y1="{gy:.1f}" x2="{qx0 + qw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{qx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{dT_tick}</text>')

    s.append(f'  <line x1="{qx0}" y1="{qy0 + qh}" x2="{qx0 + qw}" y2="{qy0 + qh}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{qx0}" y1="{qy0}" x2="{qx0}" y2="{qy0 + qh}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{qx0 + qw / 2:.1f}" y="{qy0 + qh + 38}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">持续通电时间 t (s)</text>')
    s.append(f'  <text x="{rx + 18}" y="{qy0 + qh / 2:.1f}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}" transform="rotate(-90 {rx + 18} {qy0 + qh / 2:.1f})">温升 ΔT (K)</text>')

    _, y_60 = map_r(0, 60.0)
    s.append(f'  <rect x="{qx0}" y="{qy0}" width="{qw}" height="{y_60 - qy0:.1f}" fill="{C_RED_BG}" opacity="0.6"/>')
    s.append(f'  <line x1="{qx0}" y1="{y_60:.1f}" x2="{qx0 + qw}" y2="{y_60:.1f}" stroke="{C_RED}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    s.append(f'  <text x="{qx0 + qw - 6}" y="{y_60 - 7:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="{C_RED_DARK}">热保护红线 ΔTmax = 60 K</text>')

    Req, Rth, tau_th = 0.15, 2.5, 100.0
    t_arr = np.linspace(0, 120, 200)
    for I_val, col in [(40.0, C_RED), (20.0, C_AMBER), (12.65, C_TEAL)]:
        dT_arr = (I_val**2) * Req * Rth * (1.0 - np.exp(-t_arr / tau_th))
        mask = dT_arr <= 80.0
        xs_r, ys_r = map_r(t_arr[mask], dT_arr[mask])
        s.append(f'  <polyline points="{polyline_pts(xs_r, ys_r)}" fill="none" stroke="{col}" stroke-width="2.4"/>')

    s.append(f'  <text x="{qx0 + 48}" y="{qy0 + 46}" font-size="12" font-weight="700" fill="{C_RED_DARK}">40A (10.5s 触发)</text>')
    s.append(f'  <text x="{qx0 + 168}" y="{qy0 + 96}" font-size="12" font-weight="700" fill="{C_AMBER_DARK}">20A (51s 触发)</text>')
    s.append(f'  <text x="{qx0 + 188}" y="{qy0 + 150}" font-size="12" font-weight="700" fill="{C_TEAL_DARK}">12.65A 连续安全</text>')

    s.extend(takeaway_bar(
        374, W,
        "工程边界结论：",
        "WBC/RL 约束不可写成静态常量 τmax，须随转速 ωj 实时收紧电压包络，并叠加 I²t 热积分限幅。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_stribeck_friction_id() -> str:
    W, H = 920, 415
    s = svg_header(
        W, H,
        "关节 Stribeck 摩擦非线性特征与参数辨识数值条件对比",
        "左：低速 Stribeck 负阻尼区与库仑/粘性摩擦分解；右：正规方程 AᵀA 与 Householder QR 的病态放大差异"
    )

    lx, ly, lw, lh = 24, 70, 426, 285
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(a) Stribeck 摩擦模型 τf(q̇)</text>')

    px0, py0, pw, ph = lx + 54, ly + 42, 346, 192
    v_max, f_max = 10.0, 2.0

    def map_l(v, f):
        return px0 + (v / v_max) * pw, py0 + ph - (f / f_max) * ph

    for vt in [0, 2, 4, 6, 8, 10]:
        gx, _ = map_l(vt, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{vt}</text>')
    for ft in [0.0, 0.5, 1.0, 1.5, 2.0]:
        _, gy = map_l(0, ft)
        s.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{px0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{ft:.1f}</text>')

    x_s0, _ = map_l(0, 0)
    x_s1, _ = map_l(1.2, 0)
    s.append(f'  <rect x="{x_s0:.1f}" y="{py0}" width="{x_s1 - x_s0:.1f}" height="{ph}" fill="{C_RED_BG}" opacity="0.85"/>')

    s.append(f'  <line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">关节角速度 q̇ (rad/s)</text>')
    s.append(f'  <text x="{lx + 16}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}" transform="rotate(-90 {lx + 16} {py0 + ph / 2:.1f})">摩擦力矩 (N·m)</text>')

    v = np.linspace(0.01, 10.0, 250)
    tau_c, tau_s, v_s, b = 0.65, 1.25, 0.55, 0.11
    tau_f = tau_c + (tau_s - tau_c) * np.exp(-((v / v_s) ** 2)) + b * v
    tau_cv = tau_c + b * v

    xs_f, ys_f = map_l(v, tau_f)
    xs_cv, ys_cv = map_l(v, tau_cv)
    s.append(f'  <polyline points="{polyline_pts(xs_cv, ys_cv)}" fill="none" stroke="{C_TEAL}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    s.append(f'  <polyline points="{polyline_pts(xs_f, ys_f)}" fill="none" stroke="{C_INDIGO}" stroke-width="2.6"/>')

    x_st, y_st = map_l(0.05, 1.25)
    s.append(f'  <circle cx="{x_st:.1f}" cy="{y_st:.1f}" r="4" fill="{C_RED}"/>')
    s.append(f'  <text x="{px0 + 52}" y="{py0 + 26}" font-size="12" font-weight="700" fill="{C_RED_DARK}">负阻尼爬行区 (τs → τc)</text>')
    s.append(f'  <text x="{px0 + 160}" y="{py0 + 68}" font-size="12" font-weight="600" fill="{C_INDIGO_DARK}">总 Stribeck 摩擦 τf</text>')
    s.append(f'  <text x="{px0 + 152}" y="{py0 + 148}" font-size="12" font-weight="600" fill="{C_TEAL_DARK}">库仑 + 粘性线性近似</text>')

    rx, ry, rw, rh = 470, 70, 426, 285
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(b) 参数辨识回归矩阵病态放大对比</text>')

    s.append(f'  <rect x="{rx + 18}" y="{ry + 44}" width="390" height="96" rx="8" fill="{C_RED_BG}" stroke="#fecaca" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 32}" y="{ry + 68}" font-size="13" font-weight="700" fill="{C_RED_DARK}">传统正规方程：(AᵀA) θ = Aᵀy</text>')
    s.append(f'  <text x="{rx + 32}" y="{ry + 90}" font-size="12" fill="{C_SUBTEXT}">条件数平方放大：κ(AᵀA) = κ(A)² ≈ 7.7 × 10¹⁴</text>')
    s.append(f'  <text x="{rx + 32}" y="{ry + 112}" font-size="12" fill="{C_SUBTEXT}">低激励工况下双精度浮点有效位几乎耗尽，参数剧烈漂移</text>')
    s.append(f'  <rect x="{rx + 32}" y="{ry + 122}" width="360" height="8" rx="4" fill="#fca5a5"/>')
    s.append(f'  <rect x="{rx + 32}" y="{ry + 122}" width="342" height="8" rx="4" fill="{C_RED}"/>')

    s.append(f'  <rect x="{rx + 18}" y="{ry + 156}" width="390" height="110" rx="8" fill="{C_TEAL_BG}" stroke="#99f6e4" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 32}" y="{ry + 180}" font-size="13" font-weight="700" fill="{C_TEAL_DARK}">傅里叶持续激励 + Householder QR / SVD</text>')
    s.append(f'  <text x="{rx + 32}" y="{ry + 202}" font-size="12" fill="{C_SUBTEXT}">回归矩阵条件数：κ(A) = 2.73（不构造 AᵀA）</text>')
    s.append(f'  <text x="{rx + 32}" y="{ry + 224}" font-size="12" fill="{C_SUBTEXT}">无噪基准还原误差：max|θ̂ - θ| = 5.55 × 10⁻¹⁷</text>')
    s.append(f'  <text x="{rx + 32}" y="{ry + 246}" font-size="12" font-weight="600" fill="{C_TEAL_DARK}">真值 θ = [J=0.35, b=0.082, τc=0.015]ᵀ 精确恢复</text>')

    s.extend(takeaway_bar(
        369, W,
        "工程辨识建议：",
        "激励轨迹需覆盖多频加速度与正反转速度（满足 PE 条件），严禁直接求 (AᵀA)⁻¹，务必使用 QR 或 SVD 求解。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_hybrid_actuator_clip() -> str:
    W, H = 920, 390
    s = svg_header(
        W, H,
        "前馈力矩 + 高频 PD 混合执行器控制与动态力矩包络限幅",
        "将低频 WBC 动力学前馈与电机端 20 kHz 高频位置阻尼解耦，在电流环前执行统一物理边界裁切"
    )

    s.append(f'  <rect x="24" y="70" width="872" height="260" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')

    s.append(f'  <rect x="44" y="102" width="168" height="122" rx="8" fill="{C_INDIGO_BG}" stroke="{C_INDIGO}" stroke-width="1.5"/>')
    s.append(f'  <text x="128" y="126" text-anchor="middle" font-size="13" font-weight="700" fill="{C_INDIGO_DARK}">上位机 WBC / RL</text>')
    s.append(f'  <text x="128" y="146" text-anchor="middle" font-size="12" fill="{C_MUTED}">500 Hz ~ 1 kHz</text>')
    s.append(f'  <text x="128" y="172" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">前馈 τWBC = 12.0</text>')
    s.append(f'  <text x="128" y="192" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">目标 qᵈ, q̇ᵈ, Kp, Kd</text>')
    s.append(f'  <text x="128" y="212" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">(MIT 5 参数协议)</text>')

    s.append(f'  <line x1="212" y1="163" x2="256" y2="163" stroke="{C_INDIGO}" stroke-width="2" marker-end="url(#arr-indigo)"/>')
    s.append(f'  <text x="234" y="152" text-anchor="middle" font-size="12" fill="{C_MUTED}">CAN</text>')

    s.append(f'  <rect x="262" y="102" width="194" height="122" rx="8" fill="{C_BLUE_BG}" stroke="{C_BLUE}" stroke-width="1.5"/>')
    s.append(f'  <text x="359" y="126" text-anchor="middle" font-size="13" font-weight="700" fill="{C_BLUE_DARK}">驱动器高频混合律</text>')
    s.append(f'  <text x="359" y="146" text-anchor="middle" font-size="12" fill="{C_MUTED}">20 kHz 本地编码器反馈</text>')
    s.append(f'  <text x="359" y="172" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">τraw = τWBC + KpΔq + KdΔq̇</text>')
    s.append(f'  <text x="359" y="194" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">12.0 + 0 + 3.0×0.5</text>')
    s.append(f'  <text x="359" y="214" text-anchor="middle" font-size="12" font-weight="700" fill="{C_BLUE_DARK}">= 13.5 N·m (未限幅)</text>')

    s.append(f'  <line x1="456" y1="163" x2="496" y2="163" stroke="{C_BLUE}" stroke-width="2" marker-end="url(#arr-blue)"/>')

    s.append(f'  <rect x="502" y="102" width="186" height="122" rx="8" fill="{C_AMBER_BG}" stroke="{C_AMBER}" stroke-width="1.5"/>')
    s.append(f'  <text x="595" y="126" text-anchor="middle" font-size="13" font-weight="700" fill="{C_AMBER_DARK}">动态包络硬限幅</text>')
    s.append(f'  <text x="595" y="146" text-anchor="middle" font-size="12" fill="{C_MUTED}">clip(τraw, ±τmax(ω, T))</text>')
    s.append(f'  <text x="595" y="172" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">当前边界 τmax = 13.0</text>')
    s.append(f'  <text x="595" y="194" text-anchor="middle" font-size="12" font-weight="700" fill="{C_RED_DARK}">13.5 → 13.0 N·m</text>')
    s.append(f'  <text x="595" y="214" text-anchor="middle" font-size="12" fill="{C_AMBER_DARK}">防止过流与电压饱和</text>')

    s.append(f'  <line x1="688" y1="163" x2="726" y2="163" stroke="{C_TEAL}" stroke-width="2" marker-end="url(#arr-teal)"/>')

    s.append(f'  <rect x="732" y="102" width="144" height="122" rx="8" fill="{C_TEAL_BG}" stroke="{C_TEAL}" stroke-width="1.5"/>')
    s.append(f'  <text x="804" y="126" text-anchor="middle" font-size="13" font-weight="700" fill="{C_TEAL_DARK}">FOC 电流环</text>')
    s.append(f'  <text x="804" y="146" text-anchor="middle" font-size="12" fill="{C_MUTED}">20 ~ 40 kHz</text>')
    s.append(f'  <text x="804" y="174" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">iq* = τcmd / (N·Kt)</text>')
    s.append(f'  <text x="804" y="196" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">id* = 0 (MTPA)</text>')
    s.append(f'  <text x="804" y="216" text-anchor="middle" font-size="12" fill="{C_TEAL_DARK}">SVPWM 驱动三相</text>')

    s.append(f'  <rect x="44" y="246" width="832" height="66" rx="7" fill="#f8fafc" stroke="{C_PANEL_BORDER}" stroke-width="1"/>')
    s.append(f'  <text x="60" y="270" font-size="12.5" font-weight="700" fill="{C_TEXT}">为什么必须在电机端合成 PD 并统一限幅？</text>')
    s.append(f'  <text x="60" y="294" font-size="12" fill="{C_SUBTEXT}">1) 消除总线 1~2 ms 往返延迟对微分阻尼 Kd 的相位侵蚀； 2) 防止 WBC 前馈叠加高频阻尼后突破母线电压与热限。</text>')

    s.extend(takeaway_bar(
        344, W,
        "Sim2Real 规范：",
        "仿真器中必须复现相同的混合控制律与限幅顺序（先叠加再 clip），否则大冲击工况会出现真机力矩截断失配。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_multirate_timeline() -> str:
    W, H = 920, 420
    s = svg_header(
        W, H,
        "多频率实时控制环 Rate-Monotonic (RM) 抢占调度与 WCRT 时间轴",
        "τ1(1kHz, C=0.25ms) > τ2(200Hz, C=1.2ms) > τ3(100Hz, C=2.8ms)，总利用率 U=0.770 ≤ 0.780，R3=6.95ms"
    )

    px, py, pw, ph = 24, 70, 872, 212
    s.append(f'  <rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')

    gx0, gw = 176, 696
    t_max = 10.0

    def tx(t):
        return gx0 + (t / t_max) * gw

    for ms in range(11):
        x = tx(ms)
        s.append(f'  <line x1="{x:.1f}" y1="{py + 28}" x2="{x:.1f}" y2="{py + 182}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{x:.1f}" y="{py + 198}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{ms} ms</text>')

    rows = [
        ("τ1: WBC+EKF (1kHz)", py + 52, C_INDIGO),
        ("τ2: 感知/规划 (200Hz)", py + 104, C_TEAL),
        ("τ3: NMPC (100Hz)", py + 156, C_BLUE),
    ]
    for label, ry_c, col in rows:
        s.append(f'  <text x="38" y="{ry_c + 5}" font-size="12.5" font-weight="700" fill="{col}">{label}</text>')
        s.append(f'  <line x1="{gx0}" y1="{ry_c + 16}" x2="{gx0 + gw}" y2="{ry_c + 16}" stroke="#f1f5f9" stroke-width="1"/>')

    for k in range(10):
        x0, x1 = tx(k), tx(k + 0.25)
        s.append(f'  <rect x="{x0:.1f}" y="{py + 38}" width="{x1 - x0:.1f}" height="26" rx="3" fill="{C_INDIGO}"/>')

    for t0, t1 in [(0.25, 1.0), (1.25, 1.70), (5.25, 6.0), (6.25, 6.70)]:
        x0, x1 = tx(t0), tx(t1)
        s.append(f'  <rect x="{x0:.1f}" y="{py + 90}" width="{x1 - x0:.1f}" height="26" rx="3" fill="{C_TEAL}"/>')

    for t0, t1 in [(1.70, 2.00), (2.25, 3.00), (3.25, 4.00), (4.25, 5.00), (6.70, 6.95)]:
        x0, x1 = tx(t0), tx(t1)
        s.append(f'  <rect x="{x0:.1f}" y="{py + 142}" width="{x1 - x0:.1f}" height="26" rx="3" fill="{C_BLUE}"/>')

    x_r3 = tx(6.95)
    s.append(f'  <line x1="{x_r3:.1f}" y1="{py + 28}" x2="{x_r3:.1f}" y2="{py + 178}" stroke="{C_RED}" stroke-width="1.8" stroke-dasharray="5,3"/>')
    s.append(f'  <rect x="{x_r3 + 6:.1f}" y="{py + 132}" width="176" height="40" rx="5" fill="{C_RED_BG}" stroke="#fecaca" stroke-width="1"/>')
    s.append(f'  <text x="{x_r3 + 14:.1f}" y="{py + 148}" font-size="12" font-weight="700" fill="{C_RED_DARK}">R3 = 6.95 ms 完工</text>')
    s.append(f'  <text x="{x_r3 + 14:.1f}" y="{py + 164}" font-size="12" fill="{C_RED_DARK}">距 D3=10ms 裕度 3.05ms</text>')

    cy = 294
    cards = [
        (24, 280, C_TEAL_BG, "#99f6e4", C_TEAL_DARK, "正常工况 (C3 = 2.8 ms)", "U = 0.770 ≤ 0.780 | R3 = 6.95 ms (安全)"),
        (320, 280, C_AMBER_BG, "#fde68a", C_AMBER_DARK, "超 RM 界但可调度 (C3 = 4.5 ms)", "U = 0.940 > 0.780 | R3 = 9.40 ms (勉强通过)"),
        (616, 280, C_RED_BG, "#fecaca", C_RED_DARK, "截止期违约 (C3 = 5.15 ms)", "U = 1.005 > 1.0 | R3 = 11.75 ms (超时失效)"),
    ]
    for cx, cw, bg, brd, fg, t1, t2 in cards:
        s.append(f'  <rect x="{cx}" y="{cy}" width="{cw}" height="64" rx="8" fill="{bg}" stroke="{brd}" stroke-width="1.2"/>')
        s.append(f'  <text x="{cx + 14}" y="{cy + 25}" font-size="12.5" font-weight="700" fill="{fg}">{esc(t1)}</text>')
        s.append(f'  <text x="{cx + 14}" y="{cy + 47}" font-size="12" fill="{C_SUBTEXT}">{esc(t2)}</text>')

    s.extend(takeaway_bar(
        372, W,
        "实时调度准则：",
        "RM 利用率界仅是充分条件；工程验收必须通过 WCRT 迭代验证最坏响应时间 Rᵢ ≤ Dᵢ，且禁止高频环等待低频锁。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_phase_margin_delay() -> str:
    W, H = 920, 415
    s = svg_header(
        W, H,
        "闭环纯延迟对相位裕度的侵蚀与 1 kHz 系统延迟预算分解",
        "纯延迟环节 e^(-sτd) 产生线性相位滞后 Δφ = -360°·fc·τd；保证相位损耗 ≤15° 要求 fc·τd ≤ 0.042"
    )

    lx, ly, lw, lh = 24, 70, 426, 285
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(a) 相位裕度损耗 |Δφ| 随闭环延迟 τd 变化</text>')

    px0, py0, pw, ph = lx + 54, ly + 42, 346, 192
    d_max, phi_max = 5.0, 50.0

    def map_l(d_ms, phi_deg):
        return px0 + (d_ms / d_max) * pw, py0 + ph - (phi_deg / phi_max) * ph

    for dt in [0, 1, 2, 3, 4, 5]:
        gx, _ = map_l(dt, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{dt}</text>')
    for pt in [0, 10, 20, 30, 40, 50]:
        _, gy = map_l(0, pt)
        s.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{px0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{pt}°</text>')

    _, y_15 = map_l(0, 15.0)
    s.append(f'  <rect x="{px0}" y="{y_15:.1f}" width="{pw}" height="{py0 + ph - y_15:.1f}" fill="{C_TEAL_BG}" opacity="0.7"/>')
    s.append(f'  <line x1="{px0}" y1="{y_15:.1f}" x2="{px0 + pw}" y2="{y_15:.1f}" stroke="{C_RED}" stroke-width="1.8" stroke-dasharray="6,4"/>')
    s.append(f'  <text x="{px0 + pw - 6}" y="{y_15 - 6:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="{C_RED_DARK}">15° 相位损耗红线</text>')

    s.append(f'  <line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">总闭环延迟 τd (ms)</text>')
    s.append(f'  <text x="{lx + 16}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}" transform="rotate(-90 {lx + 16} {py0 + ph / 2:.1f})">相位损耗 |Δφ| (°)</text>')

    d_arr = np.linspace(0, 5.0, 100)
    for fc, col in [(40.0, C_RED), (25.0, C_INDIGO), (15.0, C_TEAL)]:
        phi_arr = 360.0 * fc * (d_arr * 1e-3)
        mask = phi_arr <= 50.0
        xs, ys = map_l(d_arr[mask], phi_arr[mask])
        s.append(f'  <polyline points="{polyline_pts(xs, ys)}" fill="none" stroke="{col}" stroke-width="2.4"/>')

    s.append(f'  <text x="{px0 + 148}" y="{py0 + 22}" font-size="12" font-weight="700" fill="{C_RED_DARK}">fc = 40 Hz</text>')
    s.append(f'  <text x="{px0 + 244}" y="{py0 + 36}" font-size="12" font-weight="700" fill="{C_INDIGO_DARK}">fc = 25 Hz</text>')
    s.append(f'  <text x="{px0 + 266}" y="{py0 + 96}" font-size="12" font-weight="700" fill="{C_TEAL_DARK}">fc = 15 Hz</text>')

    x_23, _ = map_l(2.3, 15.0)
    s.append(f'  <line x1="{x_23:.1f}" y1="{y_15:.1f}" x2="{x_23:.1f}" y2="{py0 + ph}" stroke="{C_BLUE}" stroke-width="1.4" stroke-dasharray="3,3"/>')
    s.append(f'  <circle cx="{x_23:.1f}" cy="{y_15:.1f}" r="4.5" fill="{C_BLUE}"/>')
    s.append(f'  <text x="{x_23 + 6:.1f}" y="{py0 + ph - 8}" font-size="12" font-weight="700" fill="{C_BLUE_DARK}">2.3ms → fc≤18.3Hz</text>')

    rx, ry, rw, rh = 470, 70, 426, 285
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(b) 典型 1 kHz 四足控制链延迟预算 (总计 2.3 ms)</text>')

    bx0, by0, bw, bh = rx + 20, ry + 48, 386, 36
    segs = [
        ("传感/CAN", 0.6, C_INDIGO),
        ("EKF+WBC", 0.8, C_BLUE),
        ("下行总线", 0.4, C_TEAL),
        ("ZOH", 0.5, C_AMBER),
    ]
    cur_x = bx0
    total_d = 2.3
    for name, val, col in segs:
        seg_w = (val / total_d) * bw
        s.append(f'  <rect x="{cur_x:.1f}" y="{by0}" width="{seg_w:.1f}" height="{bh}" fill="{col}"/>')
        s.append(f'  <text x="{cur_x + seg_w / 2:.1f}" y="{by0 + 23}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">{val:.1f}ms</text>')
        cur_x += seg_w

    details = [
        (C_INDIGO, "1. 传感器采样与 CAN 上行", "0.6 ms (26%)"),
        (C_BLUE, "2. EKF 状态估计 + WBC/QP 求解", "0.8 ms (35%)"),
        (C_TEAL, "3. 驱动指令打包与 CAN 下行", "0.4 ms (17%)"),
        (C_AMBER, "4. 零阶保持器 (ZOH, Ts/2)", "0.5 ms (22%)"),
    ]
    for idx, (col, desc, val_txt) in enumerate(details):
        dy = ry + 114 + idx * 34
        s.append(f'  <rect x="{rx + 22}" y="{dy - 11}" width="12" height="12" rx="3" fill="{col}"/>')
        s.append(f'  <text x="{rx + 42}" y="{dy}" font-size="12.5" fill="{C_SUBTEXT}">{desc}</text>')
        s.append(f'  <text x="{rx + 404}" y="{dy}" text-anchor="end" font-size="12.5" font-weight="700" fill="{C_TEXT}">{val_txt}</text>')

    s.append(f'  <rect x="{rx + 20}" y="{ry + 236}" width="386" height="34" rx="6" fill="{C_BLUE_BG}" stroke="#bfdbfe" stroke-width="1"/>')
    s.append(f'  <text x="{rx + 213}" y="{ry + 257}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_BLUE_DARK}">总延迟 τd = 2.3 ms ⇒ 稳定带宽上限 fc,max ≈ 18.3 Hz</text>')

    s.extend(takeaway_bar(
        369, W,
        "带宽设计准则：",
        "高频控制环不仅是提频率，更要压缩全链路纯延迟 τd；否则高增益 PD 会在延迟滞后下触发高频抖振。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_spsc_ringbuffer() -> str:
    W, H = 920, 415
    s = svg_header(
        W, H,
        "无锁 SPSC 环形缓冲区与 MRT 异步轨迹插值架构",
        "左：Acquire/Release 内存序实现跨核零互斥锁通信；右：1 kHz 实时线程对 100 Hz MPC 轨迹的连续线性插值"
    )

    lx, ly, lw, lh = 24, 70, 434, 285
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(a) 无锁 SPSC 环形队列 (alignas(64) 防伪共享)</text>')

    s.append(f'  <rect x="{lx + 18}" y="{ly + 44}" width="174" height="66" rx="7" fill="{C_BLUE_BG}" stroke="{C_BLUE}" stroke-width="1.4"/>')
    s.append(f'  <text x="{lx + 105}" y="{ly + 68}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_BLUE_DARK}">Producer: NMPC</text>')
    s.append(f'  <text x="{lx + 105}" y="{ly + 88}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">100 Hz | store(release)</text>')

    s.append(f'  <rect x="{lx + 242}" y="{ly + 44}" width="174" height="66" rx="7" fill="{C_INDIGO_BG}" stroke="{C_INDIGO}" stroke-width="1.4"/>')
    s.append(f'  <text x="{lx + 329}" y="{ly + 68}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_INDIGO_DARK}">Consumer: WBC</text>')
    s.append(f'  <text x="{lx + 329}" y="{ly + 88}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">1 kHz | load(acquire)</text>')

    slot_y = ly + 152
    slot_w = 46
    start_x = lx + 33
    for i in range(8):
        sx = start_x + i * slot_w
        fill_c = C_TEAL_BG if i in (2, 3, 4) else "#f8fafc"
        strk_c = C_TEAL if i in (2, 3, 4) else C_BORDER
        s.append(f'  <rect x="{sx}" y="{slot_y}" width="{slot_w - 4}" height="42" rx="5" fill="{fill_c}" stroke="{strk_c}" stroke-width="1.3"/>')
        s.append(f'  <text x="{sx + 21}" y="{slot_y + 25}" text-anchor="middle" font-size="12" font-weight="600" fill="{C_TEXT}">[{i}]</text>')

    head_x = start_x + 5 * slot_w + 21
    tail_x = start_x + 2 * slot_w + 21
    s.append(f'  <path d="M {lx + 105} {ly + 110} L {lx + 105} {ly + 128} L {head_x} {ly + 128} L {head_x} {slot_y - 4}" fill="none" stroke="{C_BLUE}" stroke-width="1.8" marker-end="url(#arr-blue)"/>')
    s.append(f'  <text x="{head_x}" y="{slot_y + 62}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_BLUE_DARK}">head (写指针)</text>')

    s.append(f'  <path d="M {tail_x} {slot_y} L {tail_x} {ly + 136} L {lx + 329} {ly + 136} L {lx + 329} {ly + 114}" fill="none" stroke="{C_INDIGO}" stroke-width="1.8" marker-end="url(#arr-indigo)"/>')
    s.append(f'  <text x="{tail_x}" y="{slot_y + 62}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INDIGO_DARK}">tail (读指针)</text>')

    s.append(f'  <rect x="{lx + 18}" y="{ly + 232}" width="398" height="36" rx="6" fill="{C_TEAL_BG}" stroke="#99f6e4" stroke-width="1"/>')
    s.append(f'  <text x="{lx + 217}" y="{ly + 254}" text-anchor="middle" font-size="12" font-weight="600" fill="{C_TEAL_DARK}">零 mutex 阻塞 | 零堆分配 | 独立 64B 缓存行消除伪共享</text>')

    rx, ry, rw, rh = 474, 70, 422, 285
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(b) MRT 异步轨迹插值 (Δtocp = 15 ms)</text>')

    qx0, qy0, qw, qh = rx + 50, ry + 48, 344, 178

    def map_r(t_ms, val):
        return qx0 + (t_ms / 30.0) * qw, qy0 + qh - (val / 1.0) * qh

    for tt in [0, 8, 15, 30]:
        gx, _ = map_r(tt, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{qy0}" x2="{gx:.1f}" y2="{qy0 + qh}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{qy0 + qh + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{tt}ms</text>')

    s.append(f'  <line x1="{qx0}" y1="{qy0 + qh}" x2="{qx0 + qw}" y2="{qy0 + qh}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{qx0}" y1="{qy0}" x2="{qx0}" y2="{qy0 + qh}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{qx0 + qw / 2:.1f}" y="{qy0 + qh + 38}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">查询时间 tquery (ms)</text>')

    p0 = map_r(0, 0.25)
    p1_h = map_r(15, 0.25)
    p1 = map_r(15, 0.72)
    p2_h = map_r(30, 0.72)
    p2 = map_r(30, 0.90)
    s.append(f'  <polyline points="{p0[0]:.1f},{p0[1]:.1f} {p1_h[0]:.1f},{p1_h[1]:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2_h[0]:.1f},{p2_h[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="none" stroke="{C_RED}" stroke-width="1.8" stroke-dasharray="5,4"/>')
    s.append(f'  <polyline points="{p0[0]:.1f},{p0[1]:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="none" stroke="{C_INDIGO}" stroke-width="2.6"/>')

    for pt in [p0, p1, p2]:
        s.append(f'  <circle cx="{pt[0]:.1f}" cy="{pt[1]:.1f}" r="5" fill="{C_INDIGO}"/>')
    q_val = 0.25 + (8.0 / 15.0) * (0.72 - 0.25)
    pq = map_r(8.0, q_val)
    s.append(f'  <circle cx="{pq[0]:.1f}" cy="{pq[1]:.1f}" r="5.5" fill="{C_TEAL}"/>')
    s.append(f'  <line x1="{pq[0]:.1f}" y1="{pq[1]:.1f}" x2="{pq[0]:.1f}" y2="{qy0 + qh}" stroke="{C_TEAL}" stroke-width="1.4" stroke-dasharray="3,3"/>')

    s.append(f'  <rect x="{qx0 + 10}" y="{qy0 + 8}" width="214" height="44" rx="6" fill="{C_INDIGO_BG}" stroke="#ddd6fe" stroke-width="1"/>')
    s.append(f'  <text x="{qx0 + 20}" y="{qy0 + 26}" font-size="12" font-weight="700" fill="{C_INDIGO_DARK}">t=8ms ⇒ α = 8/15 = 0.533</text>')
    s.append(f'  <text x="{qx0 + 20}" y="{qy0 + 44}" font-size="12" fill="{C_SUBTEXT}">xᵈ = (1-α)x0 + αx1 (平滑无阶跃)</text>')

    s.append(f'  <text x="{qx0 + 186}" y="{qy0 + 132}" font-size="12" font-weight="600" fill="{C_RED_DARK}">直接保持 (阶跃抖振)</text>')

    s.extend(takeaway_bar(
        369, W,
        "架构解耦收益：",
        "SPSC 队列消除实时优先级反转，MRT 轨迹插值将 100 Hz 规划离散点无缝升频为 1 kHz 连续 WBC 参考。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_dds_qos_matrix() -> str:
    W, H = 920, 405
    s = svg_header(
        W, H,
        "ROS 2 DDS QoS (RxO) 匹配矩阵与零拷贝进程内通信机制",
        "左：Publisher/Subscriber 可靠性策略兼容性（右侧红色单元格会导致静默断流）；右：进程内零拷贝消除序列化抖动"
    )

    lx, ly, lw, lh = 24, 70, 426, 275
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(a) DDS Reliability RxO 匹配规则</text>')

    s.append(f'  <text x="{lx + 216}" y="{ly + 56}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_SUBTEXT}">Sub: BestEffort</text>')
    s.append(f'  <text x="{lx + 346}" y="{ly + 56}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_SUBTEXT}">Sub: Reliable</text>')

    s.append(f'  <text x="{lx + 18}" y="{ly + 108}" font-size="12" font-weight="700" fill="{C_SUBTEXT}">Pub: Reliable</text>')
    s.append(f'  <rect x="{lx + 154}" y="{ly + 70}" width="124" height="68" rx="7" fill="{C_TEAL_BG}" stroke="{C_TEAL}" stroke-width="1.3"/>')
    s.append(f'  <text x="{lx + 216}" y="{ly + 100}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEAL_DARK}">匹配成功</text>')
    s.append(f'  <text x="{lx + 216}" y="{ly + 120}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">提供 ≥ 需求</text>')

    s.append(f'  <rect x="{lx + 286}" y="{ly + 70}" width="124" height="68" rx="7" fill="{C_TEAL_BG}" stroke="{C_TEAL}" stroke-width="1.3"/>')
    s.append(f'  <text x="{lx + 348}" y="{ly + 100}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEAL_DARK}">匹配成功</text>')
    s.append(f'  <text x="{lx + 348}" y="{ly + 120}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">全可靠重传</text>')

    s.append(f'  <text x="{lx + 18}" y="{ly + 188}" font-size="12" font-weight="700" fill="{C_SUBTEXT}">Pub: BestEffort</text>')
    s.append(f'  <rect x="{lx + 154}" y="{ly + 150}" width="124" height="68" rx="7" fill="{C_TEAL_BG}" stroke="{C_TEAL}" stroke-width="1.3"/>')
    s.append(f'  <text x="{lx + 216}" y="{ly + 180}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEAL_DARK}">匹配成功</text>')
    s.append(f'  <text x="{lx + 216}" y="{ly + 200}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">高频传感推荐</text>')

    s.append(f'  <rect x="{lx + 286}" y="{ly + 150}" width="124" height="68" rx="7" fill="{C_RED_BG}" stroke="{C_RED}" stroke-width="1.8"/>')
    s.append(f'  <text x="{lx + 348}" y="{ly + 180}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_RED_DARK}">静默断流!</text>')
    s.append(f'  <text x="{lx + 348}" y="{ly + 200}" text-anchor="middle" font-size="12" fill="{C_RED_DARK}">QoS 不兼容</text>')

    s.append(f'  <text x="{lx + 18}" y="{ly + 252}" font-size="12" fill="{C_MUTED}">排查命令：ros2 topic info &lt;topic&gt; -v 核对两端 QoS</text>')

    rx, ry, rw, rh = 470, 70, 426, 275
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(b) 跨进程序列化 vs 进程内零拷贝通信</text>')

    s.append(f'  <text x="{rx + 18}" y="{ry + 54}" font-size="12" font-weight="700" fill="{C_RED_DARK}">默认跨进程通信 (多一次序列化 + 内核 Socket 拷贝)</text>')
    boxes_top = [(rx + 18, 94, "Node A"), (rx + 134, 154, "CDR 序列化/UDP"), (rx + 310, 96, "Node B")]
    for bx, bw_i, lbl in boxes_top:
        s.append(f'  <rect x="{bx}" y="{ry + 66}" width="{bw_i}" height="44" rx="6" fill="{C_RED_BG}" stroke="#fecaca" stroke-width="1.2"/>')
        s.append(f'  <text x="{bx + bw_i / 2:.1f}" y="{ry + 92}" text-anchor="middle" font-size="12" font-weight="600" fill="{C_RED_DARK}">{lbl}</text>')
    s.append(f'  <line x1="{rx + 112}" y1="{ry + 88}" x2="{rx + 130}" y2="{ry + 88}" stroke="{C_RED}" stroke-width="1.8" marker-end="url(#arr-red)"/>')
    s.append(f'  <line x1="{rx + 288}" y1="{ry + 88}" x2="{rx + 306}" y2="{ry + 88}" stroke="{C_RED}" stroke-width="1.8" marker-end="url(#arr-red)"/>')

    s.append(f'  <text x="{rx + 18}" y="{ry + 148}" font-size="12" font-weight="700" fill="{C_TEAL_DARK}">Intra-Process Zero-Copy (use_intra_process_comms)</text>')
    s.append(f'  <rect x="{rx + 18}" y="{ry + 160}" width="106" height="48" rx="6" fill="{C_TEAL_BG}" stroke="{C_TEAL}" stroke-width="1.4"/>')
    s.append(f'  <text x="{rx + 71}" y="{ry + 188}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEAL_DARK}">Node A (Pub)</text>')

    s.append(f'  <rect x="{rx + 150}" y="{ry + 160}" width="124" height="48" rx="6" fill="{C_INDIGO_BG}" stroke="{C_INDIGO}" stroke-width="1.4"/>')
    s.append(f'  <text x="{rx + 212}" y="{ry + 181}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INDIGO_DARK}">unique_ptr 移交</text>')
    s.append(f'  <text x="{rx + 212}" y="{ry + 199}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">共享堆地址 (0 拷贝)</text>')

    s.append(f'  <rect x="{rx + 300}" y="{ry + 160}" width="106" height="48" rx="6" fill="{C_TEAL_BG}" stroke="{C_TEAL}" stroke-width="1.4"/>')
    s.append(f'  <text x="{rx + 353}" y="{ry + 188}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEAL_DARK}">Node B (Sub)</text>')

    s.append(f'  <line x1="{rx + 124}" y1="{ry + 184}" x2="{rx + 146}" y2="{ry + 184}" stroke="{C_TEAL}" stroke-width="1.8" marker-end="url(#arr-teal)"/>')
    s.append(f'  <line x1="{rx + 274}" y1="{ry + 184}" x2="{rx + 296}" y2="{ry + 184}" stroke="{C_TEAL}" stroke-width="1.8" marker-end="url(#arr-teal)"/>')

    s.append(f'  <rect x="{rx + 18}" y="{ry + 224}" width="388" height="34" rx="6" fill="{C_BLUE_BG}" stroke="#bfdbfe" stroke-width="1"/>')
    s.append(f'  <text x="{rx + 212}" y="{ry + 245}" text-anchor="middle" font-size="12" font-weight="600" fill="{C_BLUE_DARK}">高频 IMU/图像/点云务必启用进程内零拷贝 + BestEffort</text>')

    s.extend(takeaway_bar(
        359, W,
        "ROS 2 实机规范：",
        "高频传感用 BestEffort + KeepLast(1)，控制指令/关键状态用 Reliable；收不到数据时首选 topic info -v 查 QoS。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_single_calibration_chain() -> str:
    W, H = 920, 395
    s = svg_header(
        W, H,
        "单一标定源 (Single Calibration Source) 双向坐标与力矩映射链",
        "硬件接口层统一维护零位偏置 q0=0.25 rad 与方向符号 s=-1；上层规划/WBC/RL 永远只操作标准数学坐标系"
    )

    s.append(f'  <rect x="24" y="70" width="872" height="264" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')

    s.append(f'  <rect x="44" y="96" width="184" height="156" rx="8" fill="{C_AMBER_BG}" stroke="{C_AMBER}" stroke-width="1.5"/>')
    s.append(f'  <text x="136" y="122" text-anchor="middle" font-size="13" font-weight="700" fill="{C_AMBER_DARK}">实机执行器 / 编码器</text>')
    s.append(f'  <text x="136" y="146" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">物理原始空间 (raw)</text>')
    s.append(f'  <text x="136" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEXT}">读数 qraw = 1.45 rad</text>')
    s.append(f'  <text x="136" y="212" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEXT}">指令 qrawᵈ = 1.45 rad</text>')
    s.append(f'  <text x="136" y="236" text-anchor="middle" font-size="12" fill="{C_AMBER_DARK}">力矩 τraw = s · τmath</text>')

    s.append(f'  <rect x="296" y="96" width="328" height="156" rx="8" fill="{C_INDIGO_BG}" stroke="{C_INDIGO}" stroke-width="1.8"/>')
    s.append(f'  <text x="460" y="120" text-anchor="middle" font-size="13.5" font-weight="700" fill="{C_INDIGO_DARK}">Hardware Interface (唯一标定源)</text>')
    s.append(f'  <text x="460" y="140" text-anchor="middle" font-size="12" fill="{C_MUTED}">标定参数：q0 = 0.25 rad,  s = -1 (s² = 1)</text>')

    s.append(f'  <rect x="314" y="152" width="292" height="38" rx="6" fill="#ffffff" stroke="#c4b5fd" stroke-width="1"/>')
    s.append(f'  <text x="460" y="176" text-anchor="middle" font-size="12" font-weight="600" fill="{C_TEAL_DARK}">上行：qmath = s(qraw - q0) = -1.20 rad</text>')

    s.append(f'  <rect x="314" y="200" width="292" height="38" rx="6" fill="#ffffff" stroke="#c4b5fd" stroke-width="1"/>')
    s.append(f'  <text x="460" y="224" text-anchor="middle" font-size="12" font-weight="600" fill="{C_BLUE_DARK}">下行：qrawᵈ = q0 + s·qmathᵈ = 1.45 rad</text>')

    s.append(f'  <rect x="692" y="96" width="184" height="156" rx="8" fill="{C_TEAL_BG}" stroke="{C_TEAL}" stroke-width="1.5"/>')
    s.append(f'  <text x="784" y="122" text-anchor="middle" font-size="13" font-weight="700" fill="{C_TEAL_DARK}">上层算法统一空间</text>')
    s.append(f'  <text x="784" y="146" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">URDF / Pinocchio 空间</text>')
    s.append(f'  <text x="784" y="182" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEXT}">状态 qmath = -1.20 rad</text>')
    s.append(f'  <text x="784" y="212" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEXT}">目标 qmathᵈ = -1.20 rad</text>')
    s.append(f'  <text x="784" y="236" text-anchor="middle" font-size="12" fill="{C_TEAL_DARK}">WBC / NMPC / RL</text>')

    s.append(f'  <line x1="228" y1="171" x2="290" y2="171" stroke="{C_TEAL}" stroke-width="2" marker-end="url(#arr-teal)"/>')
    s.append(f'  <line x1="624" y1="171" x2="686" y2="171" stroke="{C_TEAL}" stroke-width="2" marker-end="url(#arr-teal)"/>')
    s.append(f'  <text x="260" y="162" text-anchor="middle" font-size="12" font-weight="600" fill="{C_TEAL_DARK}">上行</text>')
    s.append(f'  <text x="656" y="162" text-anchor="middle" font-size="12" font-weight="600" fill="{C_TEAL_DARK}">上行</text>')

    s.append(f'  <line x1="692" y1="219" x2="630" y2="219" stroke="{C_BLUE}" stroke-width="2" marker-end="url(#arr-blue)"/>')
    s.append(f'  <line x1="296" y1="219" x2="234" y2="219" stroke="{C_BLUE}" stroke-width="2" marker-end="url(#arr-blue)"/>')
    s.append(f'  <text x="656" y="238" text-anchor="middle" font-size="12" font-weight="600" fill="{C_BLUE_DARK}">下行</text>')
    s.append(f'  <text x="260" y="238" text-anchor="middle" font-size="12" font-weight="600" fill="{C_BLUE_DARK}">下行</text>')

    s.append(f'  <rect x="44" y="272" width="832" height="44" rx="7" fill="{C_RED_BG}" stroke="#fecaca" stroke-width="1"/>')
    s.append(f'  <text x="60" y="299" font-size="12" font-weight="700" fill="{C_RED_DARK}">反模式警告：严禁在控制器、状态估计与驱动代码中分散写负号或加减偏置，否则往返自洽破缺会直接触发正反馈过冲。</text>')

    s.extend(takeaway_bar(
        348, W,
        "自洽验算标准：",
        "任意实机读数 qraw 经上行映射至 qmath 后，再经下行公式反算必须精确还原回 qraw（零误差闭合）。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_cross_engine_conventions() -> str:
    W, H = 920, 420
    s = svg_header(
        W, H,
        "Pinocchio / MuJoCo / Isaac Lab 跨引擎核心约定对照矩阵",
        "跨引擎部署的绝大多数异常源于四元数序、关节索引序、浮动基速度参考系与接触求解器的静默差异"
    )

    s.append(f'  <rect x="24" y="70" width="872" height="288" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')

    cols = [
        (36, 174, "对比维度", C_TEXT, "#f1f5f9"),
        (218, 214, "Pinocchio (解析动力学)", C_INDIGO_DARK, C_INDIGO_BG),
        (440, 214, "MuJoCo (高精度物理)", C_TEAL_DARK, C_TEAL_BG),
        (662, 222, "Isaac Lab / PhysX (并行RL)", C_BLUE_DARK, C_BLUE_BG),
    ]
    for cx, cw, title, fg, bg in cols:
        s.append(f'  <rect x="{cx}" y="84" width="{cw}" height="34" rx="6" fill="{bg}"/>')
        s.append(f'  <text x="{cx + cw / 2:.1f}" y="106" text-anchor="middle" font-size="12.5" font-weight="700" fill="{fg}">{title}</text>')

    rows = [
        ("四元数存储序", "[x, y, z, w] (实部在后)", "[w, x, y, z] (实部在前)", "[w, x, y, z] (Isaac Lab API)", True),
        ("关节索引顺序", "URDF 树深度优先 (DFS)", "MJCF XML 声明顺序", "PhysX 广度优先 (BFS)", True),
        ("浮动基速度系", "LOCAL 机体系 (vB, ωB)", "线速度世界系 / 角速度局部", "默认世界系 (需按需转体)", True),
        ("接触动力学", "解析刚体约束 / 无碰撞步", "凸优化软接触 (solref/imp)", "GPU TGS/PGS 刚性投影", False),
        ("典型工程职责", "实时 WBC / RNEA / 雅可比", "Sim2Sim 验收与动力学对账", "4096+ 并行 RL 策略训练", False),
    ]

    for idx, (dim, c1, c2, c3, is_risk) in enumerate(rows):
        ry = 126 + idx * 44
        row_bg = "#fff7ed" if is_risk else "#ffffff"
        border_c = "#fed7aa" if is_risk else "#f1f5f9"
        s.append(f'  <rect x="36" y="{ry}" width="848" height="38" rx="5" fill="{row_bg}" stroke="{border_c}" stroke-width="1"/>')
        dim_col = C_RED_DARK if is_risk else C_TEXT
        s.append(f'  <text x="48" y="{ry + 24}" font-size="12" font-weight="700" fill="{dim_col}">{dim}</text>')
        s.append(f'  <text x="325" y="{ry + 24}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">{c1}</text>')
        s.append(f'  <text x="547" y="{ry + 24}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">{c2}</text>')
        s.append(f'  <text x="773" y="{ry + 24}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">{c3}</text>')

    s.extend(takeaway_bar(
        372, W,
        "跨引擎对齐准则：",
        "橙色高亮三行是静默错位高发区：接入前必须以统一关节名映射表与单步 FK/RNEA/雅可比断言自动校验。"
    ))
    s.append("</svg>")
    return "\n".join(s)


def gen_explicit_vs_implicit_pd() -> str:
    W, H = 920, 420
    s = svg_header(
        W, H,
        "显式 PD 与隐式 PD 离散稳定性对比 (Ieff = 0.02 kg·m², Kd = 3.0 N·m·s/rad)",
        "左：特征根 λ 随仿真步长 Δt 演化（显式法在 Δt > 13.33 ms 失稳）；右：10 步离散速度响应时域对比"
    )

    lx, ly, lw, lh = 24, 70, 426, 290
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(a) 离散特征根 λ 随步长 Δt 变化</text>')

    px0, py0, pw, ph = lx + 54, ly + 42, 346, 198
    dt_max, lam_min, lam_max = 18.0, -1.6, 1.2

    def map_l(dt_ms, lam):
        return px0 + (dt_ms / dt_max) * pw, py0 + ph - ((lam - lam_min) / (lam_max - lam_min)) * ph

    _, y_m1 = map_l(0, -1.0)
    s.append(f'  <rect x="{px0}" y="{y_m1:.1f}" width="{pw}" height="{py0 + ph - y_m1:.1f}" fill="{C_RED_BG}" opacity="0.75"/>')

    for dt_t in [0, 4, 8, 12, 16]:
        gx, _ = map_l(dt_t, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{dt_t}</text>')
    for lt in [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0]:
        _, gy = map_l(0, lt)
        s.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{px0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{lt:.1f}</text>')

    s.append(f'  <line x1="{px0}" y1="{y_m1:.1f}" x2="{px0 + pw}" y2="{y_m1:.1f}" stroke="{C_RED}" stroke-width="1.6" stroke-dasharray="6,4"/>')
    s.append(f'  <text x="{px0 + 8}" y="{py0 + ph - 8:.1f}" font-size="12" font-weight="700" fill="{C_RED_DARK}">失稳区 |λ| &gt; 1 (振荡发散)</text>')

    s.append(f'  <line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">仿真步长 Δt (ms)</text>')
    s.append(f'  <text x="{lx + 16}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}" transform="rotate(-90 {lx + 16} {py0 + ph / 2:.1f})">特征根 λ</text>')

    I_eff, Kd = 0.02, 3.0
    dts = np.linspace(0.0, 17.0, 150)
    lam_exp = 1.0 - (Kd * dts * 1e-3) / I_eff
    lam_imp = 1.0 / (1.0 + (Kd * dts * 1e-3) / I_eff)

    xs_e, ys_e = map_l(dts, lam_exp)
    xs_i, ys_i = map_l(dts, lam_imp)
    s.append(f'  <polyline points="{polyline_pts(xs_e, ys_e)}" fill="none" stroke="{C_RED}" stroke-width="2.5"/>')
    s.append(f'  <polyline points="{polyline_pts(xs_i, ys_i)}" fill="none" stroke="{C_TEAL}" stroke-width="2.5"/>')

    x15_e, y15_e = map_l(15.0, -1.25)
    x15_i, y15_i = map_l(15.0, 1.0 / 3.25)
    s.append(f'  <circle cx="{x15_e:.1f}" cy="{y15_e:.1f}" r="4.5" fill="{C_RED}"/>')
    s.append(f'  <circle cx="{x15_i:.1f}" cy="{y15_i:.1f}" r="4.5" fill="{C_TEAL}"/>')
    s.append(f'  <text x="{px0 + 186}" y="{y15_i - 10:.1f}" font-size="12" font-weight="700" fill="{C_TEAL_DARK}">隐式 PD (15ms: λ=0.31)</text>')
    s.append(f'  <text x="{px0 + 182}" y="{y15_e - 10:.1f}" font-size="12" font-weight="700" fill="{C_RED_DARK}">显式 (15ms: λ=-1.25)</text>')

    rx, ry, rw, rh = 470, 70, 426, 290
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(b) 初始速度 q̇0 = 1.0 rad/s 的离散步进响应</text>')

    qx0, qy0, qw, qh = rx + 54, ry + 42, 346, 198
    k_max, v_min, v_max = 8.0, -4.0, 4.0

    def map_r(k_val, v_val):
        return qx0 + (k_val / k_max) * qw, qy0 + qh - ((v_val - v_min) / (v_max - v_min)) * qh

    for kt in [0, 2, 4, 6, 8]:
        gx, _ = map_r(kt, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{qy0}" x2="{gx:.1f}" y2="{qy0 + qh}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{qy0 + qh + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{kt}</text>')
    for vt in [-4, -2, 0, 2, 4]:
        _, gy = map_r(0, vt)
        s.append(f'  <line x1="{qx0}" y1="{gy:.1f}" x2="{qx0 + qw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{qx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{vt}</text>')

    s.append(f'  <line x1="{qx0}" y1="{qy0 + qh}" x2="{qx0 + qw}" y2="{qy0 + qh}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{qx0}" y1="{qy0}" x2="{qx0}" y2="{qy0 + qh}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{qx0 + qw / 2:.1f}" y="{qy0 + qh + 38}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}">离散步数 k</text>')
    s.append(f'  <text x="{rx + 16}" y="{qy0 + qh / 2:.1f}" text-anchor="middle" font-size="12" fill="{C_SUBTEXT}" transform="rotate(-90 {rx + 16} {qy0 + qh / 2:.1f})">速度 q̇k (rad/s)</text>')

    ks = np.arange(0, 9)
    v_exp15 = (-1.25) ** ks
    v_exp2 = (0.70) ** ks
    v_imp15 = (1.0 / 3.25) ** ks

    mask_e15 = np.abs(v_exp15) <= 4.0
    xs1, ys1 = map_r(ks[mask_e15], v_exp15[mask_e15])
    xs2, ys2 = map_r(ks, v_exp2)
    xs3, ys3 = map_r(ks, v_imp15)

    s.append(f'  <polyline points="{polyline_pts(xs1, ys1)}" fill="none" stroke="{C_RED}" stroke-width="2.2"/>')
    s.append(f'  <polyline points="{polyline_pts(xs2, ys2)}" fill="none" stroke="{C_BLUE}" stroke-width="2.2" stroke-dasharray="6,3"/>')
    s.append(f'  <polyline points="{polyline_pts(xs3, ys3)}" fill="none" stroke="{C_TEAL}" stroke-width="2.4"/>')

    s.append(f'  <rect x="{qx0 + 12}" y="{qy0 + 8}" width="186" height="64" rx="6" fill="#ffffff" stroke="{C_PANEL_BORDER}" stroke-width="1"/>')
    s.append(f'  <line x1="{qx0 + 22}" y1="{qy0 + 22}" x2="{qx0 + 42}" y2="{qy0 + 22}" stroke="{C_RED}" stroke-width="2.2"/>')
    s.append(f'  <text x="{qx0 + 48}" y="{qy0 + 26}" font-size="12" fill="{C_RED_DARK}">显式 15ms (发散)</text>')
    s.append(f'  <line x1="{qx0 + 22}" y1="{qy0 + 42}" x2="{qx0 + 42}" y2="{qy0 + 42}" stroke="{C_BLUE}" stroke-width="2.2" stroke-dasharray="5,3"/>')
    s.append(f'  <text x="{qx0 + 48}" y="{qy0 + 46}" font-size="12" fill="{C_BLUE_DARK}">显式 2ms (稳定)</text>')
    s.append(f'  <line x1="{qx0 + 22}" y1="{qy0 + 62}" x2="{qx0 + 42}" y2="{qy0 + 62}" stroke="{C_TEAL}" stroke-width="2.4"/>')
    s.append(f'  <text x="{qx0 + 48}" y="{qy0 + 66}" font-size="12" fill="{C_TEAL_DARK}">隐式 15ms (无条件稳)</text>')

    s.extend(takeaway_bar(
        374, W,
        "Sim2Sim 准则：",
        "大步长下高 Kd 显式 PD 极易发散；MuJoCo/Isaac 跨引擎验证需统一隐式阻尼或加密物理子步 (Δt ≤ 2 ms)。"
    ))
    s.append("</svg>")
    return "\n".join(s)


GENERATORS = {
    "eng08_pmsm_envelope.svg": gen_pmsm_envelope,
    "eng08_stribeck_friction_id.svg": gen_stribeck_friction_id,
    "eng08_hybrid_actuator_clip.svg": gen_hybrid_actuator_clip,
    "eng08_multirate_timeline.svg": gen_multirate_timeline,
    "eng08_phase_margin_delay.svg": gen_phase_margin_delay,
    "eng08_spsc_ringbuffer.svg": gen_spsc_ringbuffer,
    "eng08_dds_qos_matrix.svg": gen_dds_qos_matrix,
    "eng08_single_calibration_chain.svg": gen_single_calibration_chain,
    "eng08_cross_engine_conventions.svg": gen_cross_engine_conventions,
    "eng08_explicit_vs_implicit_pd.svg": gen_explicit_vs_implicit_pd,
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, fn in GENERATORS.items():
        path = OUT_DIR / name
        path.write_text(fn(), encoding="utf-8")
        print(f"Wrote {path.relative_to(OUT_DIR.parents[2])}")


if __name__ == "__main__":
    main()
