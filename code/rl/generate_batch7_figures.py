"""生成第七批机器人学习与强化学习矢量图（共 4 张双联图）。

输出目录: docs/assets/figures/
1. rl_gae_and_ppo_clip.svg            — GAE 指数折扣权重衰减与 PPO-Clip 代理目标饱和平台
2. rl_reward_scale_and_curriculum.svg   — 指数追踪奖励分辨带宽对比与五层加权贡献尺度
3. rl_moe_lb_and_adaboot.svg            — MoE 负载均衡 64x 尺度恒等式与 AdaBoot 估计速度使用概率
4. rl_amp_lsgan_and_reward.svg          — AMP LSGAN 判别目标分数 (+1/-1) 与风格奖励非负包络 [0,1]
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
        yv_c = float(np.clip(yv, y_min - 0.03 * (y_max - y_min), y_max + 0.03 * (y_max - y_min)))
        pts.append(f"{map_x(float(xv)):.1f},{map_y(yv_c):.1f}")
    return " ".join(pts)


# ---------------------------------------------------------------------------
# 1. rl_gae_and_ppo_clip.svg
# ---------------------------------------------------------------------------
def build_gae_and_ppo_clip_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. GAE TD 误差递推权重 (γλ)^k 偏差—方差权衡</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. PPO-Clip 代理目标曲线 L_surr (ε=0.2)</text>')

    # --- Left Panel: (gamma * lam)^k weights for k=0..15 ---
    lx0, ly0, lw, lh = 64.0, 322.0, 344.0, 238.0
    ks = np.arange(0, 16)
    gamma = 0.99
    mx_l = lambda k: lx0 + (k / 15.0) * lw
    my_l = lambda w: ly0 - (w / 1.12) * lh

    for val in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = my_l(val)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val:.2g}</text>')
    for kv in [0, 3, 6, 9, 12, 15]:
        xx = mx_l(kv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{kv}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0+lw+4:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">未来步距 k (t+k)</text>')
    parts.append(f'  <text x="{lx0+6:.1f}" y="{ly0-lh-8:.1f}" font-size="12" fill="#1e293b">误差权重 (γλ)^k</text>')

    for lam, col, dash in [
        (0.95, "#2563eb", ""),
        (0.70, "#0d9488", 'stroke-dasharray="5,3"'),
        (0.0, "#dc2626", ""),
    ]:
        ws = (gamma * lam) ** ks
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.4" {dash} points="{_polyline(ks, ws, mx_l, my_l, 0.0, 1.12)}"/>')
        for kv, wv in zip(ks[::3], ws[::3]):
            parts.append(f'  <circle cx="{mx_l(kv):.1f}" cy="{my_l(wv):.1f}" r="3.2" fill="{col}"/>')

    parts.append('  <rect x="192" y="100" width="206" height="58" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    for idx, (col, dash, lbl) in enumerate([
        ("#2563eb", "", "λ=0.95（长视野低偏差、偏高方差）"),
        ("#0d9488", 'stroke-dasharray="5,3"', "λ=0.70（中程 TD 折中）"),
        ("#dc2626", "", "λ=0（仅单步 TD₀，依赖 Critic 精度）"),
    ]):
        yy = 114 + idx * 17
        parts.append(f'  <line x1="200" y1="{yy}" x2="220" y2="{yy}" stroke="{col}" stroke-width="2.2" {dash}/>')
        parts.append(f'  <text x="230" y="{yy+3.5:.1f}" font-size="12" fill="#1e293b">{lbl}</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">终止 (b=0,c=0) 清零后续价值；超时截断 (b=1,c=0) 保末态估值不跨回合</text>')

    # --- Right Panel: PPO-Clip min(rho*A, clip(rho, 0.8, 1.2)*A) ---
    rx0, ry0, rw, rh = 524.0, 322.0, 344.0, 238.0
    rhos = np.linspace(0.4, 1.8, 281)
    eps = 0.2
    surr_pos = np.minimum(rhos * 1.0, np.clip(rhos, 1.0 - eps, 1.0 + eps) * 1.0)
    surr_neg = np.minimum(rhos * (-1.0), np.clip(rhos, 1.0 - eps, 1.0 + eps) * (-1.0))

    mx_r = lambda r: rx0 + ((r - 0.4) / 1.4) * rw
    my_r = lambda y: ry0 - ((y + 1.9) / 3.4) * rh

    # Shade [0.8, 1.2] active unclipped trust corridor
    x_l, x_r = mx_r(0.8), mx_r(1.2)
    parts.append(f'  <rect x="{x_l:.1f}" y="{ry0-rh:.1f}" width="{x_r-x_l:.1f}" height="{rh:.1f}" fill="#dbeafe" fill-opacity="0.38"/>')
    parts.append(f'  <line x1="{x_l:.1f}" y1="{ry0-rh:.1f}" x2="{x_l:.1f}" y2="{ry0:.1f}" stroke="#64748b" stroke-width="1" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{x_r:.1f}" y1="{ry0-rh:.1f}" x2="{x_r:.1f}" y2="{ry0:.1f}" stroke="#64748b" stroke-width="1" stroke-dasharray="4,3"/>')
    parts.append(f'  <line x1="{mx_r(1.0):.1f}" y1="{ry0-rh:.1f}" x2="{mx_r(1.0):.1f}" y2="{ry0:.1f}" stroke="#94a3b8" stroke-width="1"/>')

    for val in [-1.5, -1.0, 0.0, 1.0, 1.2]:
        yy = my_r(val)
        st = "#94a3b8" if val == 0.0 else "#e2e8f0"
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val:+.1f}</text>')
    for rv in [0.4, 0.8, 1.0, 1.2, 1.6, 1.8]:
        xx = mx_r(rv)
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{rv:.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">概率密度比 ρ = π/π_old</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-8:.1f}" font-size="12" fill="#1e293b">最大化目标 L_surr</text>')

    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.6" points="{_polyline(rhos, surr_pos, mx_r, my_r, -1.9, 1.5)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.6" points="{_polyline(rhos, surr_neg, mx_r, my_r, -1.9, 1.5)}"/>')

    parts.append(f'  <circle cx="{mx_r(1.2):.1f}" cy="{my_r(1.2):.1f}" r="4.0" fill="#2563eb"/>')
    parts.append(f'  <text x="{mx_r(1.50):.1f}" y="{my_r(1.30):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1d4ed8">A&gt;0 上限封顶 (+1.2)</text>')
    parts.append(f'  <circle cx="{mx_r(0.8):.1f}" cy="{my_r(-0.8):.1f}" r="4.0" fill="#dc2626"/>')
    parts.append(f'  <text x="{mx_r(0.62):.1f}" y="{my_r(-0.62):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#dc2626">A&lt;0 零梯平台</text>')
    parts.append(f'  <text x="{mx_r(1.50):.1f}" y="{my_r(-1.25):.1f}" text-anchor="middle" font-size="12" fill="#dc2626">A&lt;0 未截断继续惩罚</text>')
    parts.append(f'  <text x="{mx_r(1.0):.1f}" y="{ry0-rh+15:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#1d4ed8">有效区间 [0.8, 1.2]</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">Clip 截断超出信赖域的目标收益增量，而非直接硬裁剪关节角或力矩</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">GAE 双开关区分终止与截断；PPO-Clip 限制代理目标收益而非直接硬裁剪关节步长</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. rl_reward_scale_and_curriculum.svg
# ---------------------------------------------------------------------------
def build_reward_scale_and_curriculum_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. 指数追踪奖励分辨尺度 exp(-e²/σ_v)</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. 原始量级 vs 实际每步贡献 w_i·r_i 尺度对照</text>')

    # --- Left Panel: Exponential reward exp(-e^2 / sigma_v) ---
    lx0, ly0, lw, lh = 64.0, 322.0, 344.0, 238.0
    es = np.linspace(0.0, 1.2, 161)
    mx_l = lambda e: lx0 + (e / 1.2) * lw
    my_l = lambda r: ly0 - (r / 1.12) * lh

    for val in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = my_l(val)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val:.2g}</text>')
    for ev in [0.3, 0.6, 0.9, 1.2]:
        xx = mx_l(ev)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{ev:.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0+lw+4:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">速度误差 ||v - v_cmd|| (m/s)</text>')
    parts.append(f'  <text x="{lx0+6:.1f}" y="{ly0-lh-8:.1f}" font-size="12" fill="#1e293b">任务奖励 r_v</text>')

    for sig, col, dash in [
        (0.02, "#dc2626", 'stroke-dasharray="5,3"'),
        (0.08, "#2563eb", ""),
        (0.25, "#0d9488", ""),
    ]:
        rv = np.exp(-(es**2) / sig)
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.4" {dash} points="{_polyline(es, rv, mx_l, my_l, 0.0, 1.12)}"/>')

    # Annotate flat dead-signal zone for tight sigma_v = 0.02
    parts.append(f'  <rect x="{mx_l(0.45):.1f}" y="{my_l(0.14):.1f}" width="{mx_l(1.18)-mx_l(0.45):.1f}" height="{my_l(0.0)-my_l(0.14):.1f}" fill="#fee2e2" fill-opacity="0.55"/>')
    parts.append(f'  <text x="{mx_l(0.82):.1f}" y="{my_l(0.06):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#991b1b">σ_v=0.02 平坦无区分区</text>')

    parts.append('  <rect x="206" y="88" width="194" height="58" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    for idx, (col, dash, lbl) in enumerate([
        ("#dc2626", 'stroke-dasharray="5,3"', "σ_v = 0.02（过窄，早期难拿分）"),
        ("#2563eb", "", "σ_v = 0.08（平衡区分度）"),
        ("#0d9488", "", "σ_v = 0.25（过宽，大误仍高分）"),
    ]):
        yy = 102 + idx * 17
        parts.append(f'  <line x1="214" y1="{yy}" x2="234" y2="{yy}" stroke="{col}" stroke-width="2.2" {dash}/>')
        parts.append(f'  <text x="239" y="{yy+3.5:.1f}" font-size="12" fill="#1e293b">{lbl}</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">无模型 PPO 不沿 ∂r/∂a 反传，平坦区失灵源于有效优势信号丧失</text>')

    # --- Right Panel: Weighted step contribution w_i * r_i comparison ---
    rx0, ry0, rw, rh = 576.0, 320.0, 290.0, 236.0
    mx_b = lambda v: rx0 + ((v + 0.6) / 1.8) * rw
    zero_x = mx_b(0.0)
    parts.append(f'  <line x1="{zero_x:.1f}" y1="{ry0-rh:.1f}" x2="{zero_x:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5"/>')
    for val in [-0.4, 0.0, 0.4, 0.8, 1.0]:
        xx = mx_b(val)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0-rh:.1f}" x2="{xx:.1f}" y2="{ry0:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{val:+.1f}</text>')
    parts.append(f'  <text x="{rx0+rw:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">单步实际贡献示例 w_i·r_i</text>')

    items = [
        ("速度跟踪 (+1.0)", +0.85, "r∈[0,1]", "#2563eb"),
        ("偏航跟踪 (+0.5)", +0.38, "r∈[0,1]", "#0d9488"),
        ("姿态稳态 (-1.0)", -0.15, "g²≈0.15", "#d97706"),
        ("动作速率 (-0.02)", -0.32, "Δa²≈16", "#dc2626"),
        ("力矩 (-0.001)", -0.09, "τ²≈90", "#dc2626"),
    ]
    bar_h = 26.0
    for idx, (lbl, contrib, raw_note, col) in enumerate(items):
        yc = ry0 - rh + 30.0 + idx * 42.0
        parts.append(f'  <text x="{rx0-8:.1f}" y="{yc+4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{lbl}</text>')
        x1 = min(zero_x, mx_b(contrib))
        bw = abs(mx_b(contrib) - zero_x)
        parts.append(f'  <rect x="{x1:.1f}" y="{yc-bar_h/2:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" rx="4" fill="{col}" fill-opacity="0.85"/>')
        if contrib >= 0:
            parts.append(f'  <text x="{mx_b(contrib)+6:.1f}" y="{yc+4:.1f}" text-anchor="start" font-size="12" font-weight="600" fill="{col}">{contrib:+.2f} ({raw_note})</text>')
        else:
            parts.append(f'  <text x="{zero_x+6:.1f}" y="{yc+4:.1f}" text-anchor="start" font-size="12" font-weight="600" fill="{col}">{contrib:+.2f} ({raw_note})</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">严禁仅比权重数字大小：必须乘原始量级检查实际 w_i·r_i 占比</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">指数平坦源于有效优势区分度下降；须比较 w_i·r_i 实际量级贡献而非裸权重数值</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 3. rl_moe_lb_and_adaboot.svg
# ---------------------------------------------------------------------------
def build_moe_lb_and_adaboot_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. MoE 两式恒等对比 L_B = K²L_A + 1 (K=8, 64×)</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. DreamWaQ AdaBoot p_boot = 1 - tanh(CV)</text>')

    # --- Left Panel: MoE L_A vs L_B across peak expert concentration p1 in [1/8, 1] ---
    # Let expert 1 have usage p1, remaining 7 share (1-p1)/7 evenly
    K = 8
    p1s = np.linspace(1.0 / K, 1.0, 121)
    L_As = np.zeros_like(p1s)
    L_Bs = np.zeros_like(p1s)
    for i, p1 in enumerate(p1s):
        rest = (1.0 - p1) / (K - 1)
        wbar = np.array([p1] + [rest] * (K - 1))
        L_As[i] = float(np.mean((wbar - 1.0 / K) ** 2))
        L_Bs[i] = float(K * np.sum(wbar**2))

    lx0, ly0, lw, lh = 64.0, 322.0, 336.0, 238.0
    mx_l = lambda p: lx0 + ((p - 0.125) / 0.875) * lw
    # Plot L_B on [0, 8.5] and scaled 64*L_A (plus shifted baseline) vs raw L_A*64 to show exact parallel slope!
    my_l = lambda val: ly0 - (val / 8.5) * lh

    for val in [0, 2, 4, 6, 8]:
        yy = my_l(val)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val}</text>')
    for pv in [0.3, 0.5, 0.7, 0.9, 1.0]:
        xx = mx_l(pv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{pv:g}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0+lw+4:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">单专家最大平均权重 ω̄₁ (0.125=均匀)</text>')
    parts.append(f'  <text x="{lx0+6:.1f}" y="{ly0-lh-8:.1f}" font-size="12" fill="#1e293b">均衡损失量值</text>')

    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.6" points="{_polyline(p1s, L_Bs, mx_l, my_l, 0.0, 8.5)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{_polyline(p1s, L_As, mx_l, my_l, 0.0, 8.5)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.0" stroke-dasharray="5,3" points="{_polyline(p1s, 64.0*L_As + 1.0, mx_l, my_l, 0.0, 8.5)}"/>')

    parts.append(f'  <circle cx="{mx_l(0.125):.1f}" cy="{my_l(1.0):.1f}" r="3.8" fill="#dc2626"/>')
    parts.append(f'  <circle cx="{mx_l(0.125):.1f}" cy="{my_l(0.0):.1f}" r="3.8" fill="#2563eb"/>')

    parts.append('  <rect x="76" y="88" width="218" height="58" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    for idx, (col, dash, lbl) in enumerate([
        ("#dc2626", "", "L_B = K∑ω̄² （基线 1.0 → 坍缩 8.0）"),
        ("#0d9488", 'stroke-dasharray="5,3"', "64·L_A + 1 （与 L_B 严格重合）"),
        ("#2563eb", "", "L_A 源码式（0.0 → 0.109，梯度小 64 倍）"),
    ]):
        yy = 102 + idx * 17
        parts.append(f'  <line x1="84" y1="{yy}" x2="104" y2="{yy}" stroke="{col}" stroke-width="2.2" {dash}/>')
        parts.append(f'  <text x="109" y="{yy+3.5:.1f}" font-size="12" fill="#1e293b">{lbl}</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">替换均衡公式时梯度尺度剧变 K² 倍（8专家 64×），严禁直接沿用系数 β</text>')

    # --- Right Panel: AdaBoot p_boot = 1 - tanh(CV) ---
    rx0, ry0, rw, rh = 528.0, 322.0, 336.0, 238.0
    cvs = np.linspace(0.0, 2.0, 161)
    pboots = 1.0 - np.tanh(cvs)
    mx_r = lambda cv: rx0 + (cv / 2.0) * rw
    my_r = lambda p: ry0 - (p / 1.12) * rh

    for val in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = my_r(val)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val:.2g}</text>')
    for cv in [0.5, 1.0, 1.5, 2.0]:
        xx = mx_r(cv)
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-lh:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{cv:.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">奖励变异系数 CV(R) = std/mean</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-8:.1f}" font-size="12" fill="#1e293b">使用估计速度概率 p_boot</text>')

    parts.append(f'  <polyline fill="none" stroke="#0d9488" stroke-width="2.8" points="{_polyline(cvs, pboots, mx_r, my_r, 0.0, 1.12)}"/>')

    # Reference markers at CV=0.1 and CV=1.0
    p01, p10 = 1.0 - math.tanh(0.1), 1.0 - math.tanh(1.0)
    for cv, pv, col, lbl, dx, dy in [
        (0.1, p01, "#16a34a", "CV=0.1 → p_boot=0.900 (主用估计 v_hat)", 12, -10),
        (1.0, p10, "#dc2626", "CV=1.0→p=0.24 (多用真值)", -6, -16),
    ]:
        cx, cy = mx_r(cv), my_r(pv)
        parts.append(f'  <line x1="{cx:.1f}" y1="{ry0:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" stroke="{col}" stroke-width="1.1" stroke-dasharray="3,3"/>')
        parts.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.5"/>')
        parts.append(f'  <text x="{cx+dx:.1f}" y="{cy+dy:.1f}" font-size="12" font-weight="600" fill="{col}">{lbl}</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">p_boot 越大策略越常采用自身估计 v̂_t（并非真值概率，勿写反）</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">8 专家均匀 MSE 与 K∑p² 相差 64× 梯度尺度；AdaBoot 概率越大越常采用估计速度 v̂_t</text>')
    parts.append("</svg>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 4. rl_amp_lsgan_and_reward.svg
# ---------------------------------------------------------------------------
def build_amp_lsgan_and_reward_svg() -> str:
    parts = _svg_header()
    parts.append('  <text x="230" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. AMP 判别器 LSGAN 损失曲线 (目标 ±1)</text>')
    parts.append('  <text x="690" y="34" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. 风格奖励转换曲线 r_t^S = max(0, 1 - 0.25(d-1)²)</text>')

    # --- Left Panel: (d - 1)^2 and (d + 1)^2 across d in [-1.8, 1.8] ---
    ds = np.linspace(-1.8, 1.8, 181)
    l_ref = (ds - 1.0) ** 2
    l_pol = (ds + 1.0) ** 2
    lx0, ly0, lw, lh = 64.0, 322.0, 344.0, 238.0
    mx_l = lambda d: lx0 + ((d + 1.8) / 3.6) * lw
    my_l = lambda y: ly0 - (y / 8.4) * lh

    for val in [0, 2, 4, 6, 8]:
        yy = my_l(val)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0+lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val}</text>')
    for dv in [-1.5, -1.0, 0.0, 1.0, 1.5]:
        xx = mx_l(dv)
        st = "#94a3b8" if dv == 0.0 else "#e2e8f0"
        parts.append(f'  <line x1="{xx:.1f}" y1="{ly0:.1f}" x2="{xx:.1f}" y2="{ly0-lh:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ly0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{dv:+.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0+lw+8:.1f}" y2="{ly0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0-lh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{lx0+lw+4:.1f}" y="{ly0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">判别器输出 d = D_ψ(s_t, s_t+1)</text>')
    parts.append(f'  <text x="{lx0+6:.1f}" y="{ly0-lh-8:.1f}" font-size="12" fill="#1e293b">LSGAN 平方损失</text>')

    parts.append(f'  <polyline fill="none" stroke="#16a34a" stroke-width="2.5" points="{_polyline(ds, l_ref, mx_l, my_l, 0.0, 8.4)}"/>')
    parts.append(f'  <polyline fill="none" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="5,3" points="{_polyline(ds, l_pol, mx_l, my_l, 0.0, 8.4)}"/>')

    parts.append(f'  <circle cx="{mx_l(1.0):.1f}" cy="{my_l(0.0):.1f}" r="4.2" fill="#16a34a"/>')
    parts.append(f'  <text x="{mx_l(1.0):.1f}" y="{my_l(0.45):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#15803d">参考目标 +1</text>')
    parts.append(f'  <circle cx="{mx_l(-1.0):.1f}" cy="{my_l(0.0):.1f}" r="4.2" fill="#dc2626"/>')
    parts.append(f'  <text x="{mx_l(-1.0):.1f}" y="{my_l(0.45):.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="#dc2626">策略目标 -1</text>')

    parts.append('  <rect x="130" y="92" width="210" height="44" rx="6" fill="#ffffff" fill-opacity="0.94" stroke="#cbd5e1"/>')
    parts.append('  <line x1="138" y1="107" x2="158" y2="107" stroke="#16a34a" stroke-width="2.5"/>')
    parts.append('  <text x="163" y="110.5" font-size="12" fill="#1e293b">参考样本项 (D - 1)² → 只更新 D_ψ</text>')
    parts.append('  <line x1="138" y1="125" x2="158" y2="125" stroke="#dc2626" stroke-width="2.5" stroke-dasharray="5,3"/>')
    parts.append('  <text x="163" y="128.5" font-size="12" fill="#1e293b">策略样本项 (D + 1)² → 不反传 Actor</text>')

    parts.append('  <text x="230" y="388" text-anchor="middle" font-size="12" fill="#475569">原始 LSGAN 以 ±1 为分界目标分值（并非 0%/100% 概率）</text>')

    # --- Right Panel: Style Reward r_S = max(0, 1 - 0.25*(d - 1)^2) ---
    ds_r = np.linspace(-1.6, 2.4, 201)
    r_style = np.maximum(0.0, 1.0 - 0.25 * ((ds_r - 1.0) ** 2))
    rx0, ry0, rw, rh = 524.0, 322.0, 344.0, 238.0
    mx_r = lambda d: rx0 + ((d + 1.6) / 4.0) * rw
    my_r = lambda r: ry0 - (r / 1.15) * rh

    for val in [0.0, 0.25, 0.5, 0.75, 1.0]:
        yy = my_r(val)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0+rw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0-7:.1f}" y="{yy+4:.1f}" text-anchor="end" font-size="12" fill="#475569">{val:.2g}</text>')
    for dv in [-1.0, 0.0, 1.0, 2.0]:
        xx = mx_r(dv)
        st = "#94a3b8" if dv == 0.0 else "#e2e8f0"
        parts.append(f'  <line x1="{xx:.1f}" y1="{ry0:.1f}" x2="{xx:.1f}" y2="{ry0-rh:.1f}" stroke="{st}" stroke-width="1"/>')
        parts.append(f'  <text x="{xx:.1f}" y="{ry0+15:.1f}" text-anchor="middle" font-size="12" fill="#475569">{dv:+.0f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0+rw+8:.1f}" y2="{ry0:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry0:.1f}" x2="{rx0:.1f}" y2="{ry0-rh-10:.1f}" stroke="#1e293b" stroke-width="1.5" marker-end="url(#arrow-dark)"/>')
    parts.append(f'  <text x="{rx0+rw+4:.1f}" y="{ry0+38:.1f}" text-anchor="end" font-size="12" fill="#1e293b">判别器输出分值 d_t</text>')
    parts.append(f'  <text x="{rx0+6:.1f}" y="{ry0-rh-8:.1f}" font-size="12" fill="#1e293b">风格奖励 r_t^S ∈ [0,1]</text>')

    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.8" points="{_polyline(ds_r, r_style, mx_r, my_r, 0.0, 1.15)}"/>')
    for d_pt, r_pt, col, lbl, ox, oy in [
        (-1.0, 0.0, "#dc2626", "d=-1 → r^S=0.00", -4, -12),
        (0.0, 0.75, "#d97706", "d=0 → r^S=0.75", -54, 14),
        (1.0, 1.0, "#16a34a", "d=+1 → r^S=1.00 (峰值)", 0, -12),
    ]:
        px, py = mx_r(d_pt), my_r(r_pt)
        parts.append(f'  <circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="1.4"/>')
        parts.append(f'  <text x="{px+ox:.1f}" y="{py+oy:.1f}" text-anchor="middle" font-size="12" font-weight="600" fill="{col}">{lbl}</text>')

    parts.append('  <text x="690" y="388" text-anchor="middle" font-size="12" fill="#475569">r_t^S 全程非负：低分表示少加风格激励，并非负惩罚或必致负优势</text>')
    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">原始 LSGAN 目标为 ±1 分值而非概率；风格奖励 r_t^S 全程非负，低分不自动等于负优势</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "rl_gae_and_ppo_clip.svg": build_gae_and_ppo_clip_svg,
        "rl_reward_scale_and_curriculum.svg": build_reward_scale_and_curriculum_svg,
        "rl_moe_lb_and_adaboot.svg": build_moe_lb_and_adaboot_svg,
        "rl_amp_lsgan_and_reward.svg": build_amp_lsgan_and_reward_svg,
    }
    for name, fn in builders.items():
        svg_text = fn()
        ET.fromstring(svg_text)
        out = FIG_DIR / name
        out.write_text(svg_text, encoding="utf-8")
        print(f"[OK] {out}")


if __name__ == "__main__":
    main()
