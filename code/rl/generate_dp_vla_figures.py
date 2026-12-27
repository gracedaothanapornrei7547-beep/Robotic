"""生成 Ch07 新增专题（行为克隆、Diffusion Policy 与 VLA 前沿）的 720px 白底矢量图。

输出目录: docs/assets/figures/
1. dp_vla_multimodal_mse_vs_diffusion.svg — 双峰动作分布下 MSE 均值坍缩与 Diffusion 反向去噪分叉（Python 数值计算）
2. dp_vla_action_chunk_architecture.svg     — Diffusion Policy / VLA 滚动时域动作块与高频底层控制分层架构
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
FIG_DIR = ROOT_DIR / "docs" / "assets" / "figures"
FONT_STACK = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"


def _defs_markers() -> str:
    colors = {
        "arr-dark": "#334155",
        "arr-blue": "#2563eb",
        "arr-teal": "#0d9488",
        "arr-purple": "#6d28d9",
        "arr-amber": "#d97706",
        "arr-red": "#dc2626",
        "arr-gray": "#64748b",
    }
    lines = ["  <defs>"]
    for mid, col in colors.items():
        lines.append(
            f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
            f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{col}"/></marker>'
        )
    lines.append("  </defs>")
    return "\n".join(lines)


def build_multimodal_mse_vs_diffusion_svg() -> str:
    w, h = 720, 380
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="{FONT_STACK}">',
        _defs_markers(),
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
        f'  <rect x="6" y="6" width="{w - 12}" height="{h - 12}" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>',
        '  <line x1="360" y1="18" x2="360" y2="362" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
        '  <text x="180" y="30" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">1. MSE 回归在双峰动作分布下的均值坍缩</text>',
        '  <text x="540" y="30" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">2. Diffusion 反向去噪沿得分场分叉至双峰</text>',
    ]

    # --- Left panel: 1D action density p(a|o) = 0.5 N(-1, 0.22^2) + 0.5 N(+1, 0.22^2) ---
    lx0, ly0, lw, lh = 52.0, 290.0, 282.0, 195.0
    a_min, a_max = -2.0, 2.0
    p_max = 1.05
    mx_l = lambda a: lx0 + ((a - a_min) / (a_max - a_min)) * lw
    my_l = lambda p: ly0 - (p / p_max) * lh

    # Forbidden collision band [-0.35, 0.35]
    bx1, bx2 = mx_l(-0.35), mx_l(0.35)
    parts.append(
        f'  <rect x="{bx1:.1f}" y="{ly0 - lh:.1f}" width="{bx2 - bx1:.1f}" height="{lh:.1f}" '
        f'fill="#fee2e2" fill-opacity="0.72"/>'
    )
    parts.append(
        f'  <text x="{mx_l(0.0):.1f}" y="{ly0 - lh + 16:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#b91c1c">障碍碰撞禁区</text>'
    )

    for pv in [0.0, 0.5, 1.0]:
        yy = my_l(pv)
        parts.append(f'  <line x1="{lx0:.1f}" y1="{yy:.1f}" x2="{lx0 + lw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 6:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">{pv:.1f}</text>')
    for av in [-1.5, -1.0, 0.0, 1.0, 1.5]:
        xx = mx_l(av)
        parts.append(f'  <text x="{xx:.1f}" y="{ly0 + 16:.1f}" text-anchor="middle" font-size="11.5" fill="#475569">{av:+.1f}</text>')

    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0 + lw + 6:.1f}" y2="{ly0:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly0 - lh - 8:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{lx0 + 6:.1f}" y="{ly0 - lh - 10:.1f}" font-size="11.5" fill="#334155">专家密度 p(a|o)</text>')
    parts.append(f'  <text x="{lx0 + lw:.1f}" y="{ly0 + 34:.1f}" text-anchor="end" font-size="11.5" fill="#334155">横向动作 a</text>')

    sigma = 0.22
    as_grid = np.linspace(a_min, a_max, 240)
    pdf = 0.5 * (
        np.exp(-0.5 * ((as_grid + 1.0) / sigma) ** 2) + np.exp(-0.5 * ((as_grid - 1.0) / sigma) ** 2)
    ) / (sigma * math.sqrt(2.0 * math.pi))
    pts_pdf = " ".join(f"{mx_l(float(a)):.1f},{my_l(float(p)):.1f}" for a, p in zip(as_grid, pdf))
    parts.append(f'  <polyline fill="none" stroke="#2563eb" stroke-width="2.4" points="{pts_pdf}"/>')

    # Mode peaks and MSE mean
    p_peak = float(0.5 / (sigma * math.sqrt(2.0 * math.pi)))
    parts.append(f'  <circle cx="{mx_l(-1.0):.1f}" cy="{my_l(p_peak):.1f}" r="4.2" fill="#0d9488"/>')
    parts.append(f'  <circle cx="{mx_l(1.0):.1f}" cy="{my_l(p_peak):.1f}" r="4.2" fill="#0d9488"/>')
    parts.append(f'  <text x="{mx_l(-1.0):.1f}" y="{my_l(p_peak) - 8:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0d9488">左绕行 -1</text>')
    parts.append(f'  <text x="{mx_l(1.0):.1f}" y="{my_l(p_peak) - 8:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0d9488">右绕行 +1</text>')

    # MSE optimal output E[a|o] = 0
    parts.append(f'  <line x1="{mx_l(0.0):.1f}" y1="{ly0:.1f}" x2="{mx_l(0.0):.1f}" y2="{my_l(0.52):.1f}" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="4,3"/>')
    parts.append(f'  <circle cx="{mx_l(0.0):.1f}" cy="{my_l(0.0):.1f}" r="5" fill="#dc2626"/>')
    parts.append(f'  <text x="{mx_l(0.0):.1f}" y="{my_l(0.58):.1f}" text-anchor="middle" font-size="11.5" font-weight="700" fill="#dc2626">MSE 最优输出 E[a|o]=0</text>')
    parts.append('  <text x="180" y="352" text-anchor="middle" font-size="11.5" fill="#475569">均方误差求期望，把两套合法策略平均成撞障零动作</text>')

    # --- Right panel: Exact analytical reverse denoising trajectories (k: K->0 mapped to x, action a mapped to y) ---
    rx0, ry_mid, rw, rh_half = 408.0, 190.0, 276.0, 92.0
    # x maps denoising step s from 0 (noise k=K) to 1 (clean k=0)
    mx_r = lambda s: rx0 + s * rw
    my_r = lambda a: ry_mid - (a / 2.2) * rh_half

    # Obstacle band near clean side (s in [0.55, 1.0], |a| <= 0.35)
    oy1, oy2 = my_r(0.35), my_r(-0.35)
    parts.append(
        f'  <rect x="{mx_r(0.55):.1f}" y="{oy1:.1f}" width="{rw * 0.45:.1f}" height="{oy2 - oy1:.1f}" '
        f'fill="#fee2e2" fill-opacity="0.72"/>'
    )
    parts.append(
        f'  <text x="{mx_r(0.84):.1f}" y="{ry_mid + 4:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#b91c1c">无效中区</text>'
    )

    for av in [-1.5, -1.0, 0.0, 1.0, 1.5]:
        yy = my_r(av)
        parts.append(f'  <line x1="{rx0:.1f}" y1="{yy:.1f}" x2="{rx0 + rw:.1f}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0 - 6:.1f}" y="{yy + 4:.1f}" text-anchor="end" font-size="11.5" fill="#475569">{av:+.1f}</text>')

    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry_mid + rh_half + 8:.1f}" x2="{rx0 + rw + 6:.1f}" y2="{ry_mid + rh_half + 8:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <line x1="{rx0:.1f}" y1="{ry_mid + rh_half + 8:.1f}" x2="{rx0:.1f}" y2="{ry_mid - rh_half - 10:.1f}" stroke="#334155" stroke-width="1.4" marker-end="url(#arr-dark)"/>')
    parts.append(f'  <text x="{rx0:.1f}" y="{ry_mid + rh_half + 24:.1f}" font-size="11.5" fill="#475569">纯高斯噪声 a_K</text>')
    parts.append(f'  <text x="{rx0 + rw:.1f}" y="{ry_mid + rh_half + 24:.1f}" text-anchor="end" font-size="11.5" fill="#475569">干净动作 a_0</text>')

    # Simulate exact DDPM reverse PF-ODE / deterministic DDIM trajectories under exact mixture score
    K_steps = 40
    betas = np.linspace(0.015, 0.16, K_steps)
    alphas = 1.0 - betas
    abar = np.cumprod(alphas)

    def exact_x0_hat(a_k: float, ab: float) -> float:
        # Posterior mean E[a0 | a_k] for p(a0) = 0.5 delta(-1) + 0.5 delta(+1)
        m = math.sqrt(ab)
        v = 1.0 - ab
        # log ratio of N(a_k; +m, v) vs N(a_k; -m, v) is 2 * a_k * m / v
        return math.tanh((a_k * m) / max(v, 1e-6))

    inits = [-1.6, -0.8, -0.22, 0.22, 0.8, 1.6]
    for a_init in inits:
        a = a_init
        xs_traj = [0.0]
        ys_traj = [a]
        for idx in range(K_steps - 1, -1, -1):
            ab_t = float(abar[idx])
            ab_prev = float(abar[idx - 1]) if idx > 0 else 1.0
            x0_hat = exact_x0_hat(a, ab_t)
            eps_hat = (a - math.sqrt(ab_t) * x0_hat) / math.sqrt(max(1.0 - ab_t, 1e-8))
            a = math.sqrt(ab_prev) * x0_hat + math.sqrt(max(1.0 - ab_prev, 1e-8)) * eps_hat
            s = (K_steps - idx) / K_steps
            xs_traj.append(s)
            ys_traj.append(a)
        col = "#0d9488" if a > 0 else "#6d28d9"
        pts_t = " ".join(f"{mx_r(xs):.1f},{my_r(ys):.1f}" for xs, ys in zip(xs_traj, ys_traj))
        parts.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.1" points="{pts_t}"/>')
        parts.append(f'  <circle cx="{mx_r(0.0):.1f}" cy="{my_r(a_init):.1f}" r="3.0" fill="#64748b"/>')
        parts.append(f'  <circle cx="{mx_r(1.0):.1f}" cy="{my_r(a):.1f}" r="3.8" fill="{col}"/>')

    parts.append(f'  <text x="{mx_r(0.88):.1f}" y="{my_r(1.36):.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0d9488">收敛至 +1</text>')
    parts.append(f'  <text x="{mx_r(0.88):.1f}" y="{my_r(-1.42):.1f}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#6d28d9">收敛至 -1</text>')
    parts.append('  <text x="540" y="352" text-anchor="middle" font-size="11.5" fill="#475569">按不同随机初值沿精确得分场反推，自然避开碰撞中区</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_action_chunk_architecture_svg() -> str:
    w, h = 720, 390
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" font-family="{FONT_STACK}">',
        _defs_markers(),
        f'  <rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff"/>',
        f'  <rect x="6" y="6" width="{w - 12}" height="{h - 12}" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>',
        '  <text x="360" y="30" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">模仿学习与 VLA 滚动时域动作块架构及混合控制接口</text>',
    ]

    def box(x: float, y: float, bw: float, bh: float, fill: str, stroke: str, title: str, sub: str, title_col: str = "#0f172a") -> None:
        parts.append(f'  <rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>')
        parts.append(f'  <text x="{x + bw / 2:.1f}" y="{y + 23:.1f}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{title_col}">{title}</text>')
        if sub:
            parts.append(f'  <text x="{x + bw / 2:.1f}" y="{y + 42:.1f}" text-anchor="middle" font-size="11.5" fill="#475569">{sub}</text>')

    # Top semantic / observation inputs
    box(28, 54, 152, 58, "#eff6ff", "#2563eb", "多模态观测窗 O_t", "T_o 帧图像 + 本体状态", "#1d4ed8")
    box(28, 134, 152, 54, "#f5f3ff", "#6d28d9", "语言指令与任务目标", "可选 VLM 语义先验", "#5b21b6")

    # Middle policy conditioning + denoising block
    box(224, 54, 240, 134, "#f8fafc", "#334155", "条件策略核心（10–30 Hz）", "")
    parts.append('  <text x="344" y="96" text-anchor="middle" font-size="11.5" fill="#334155">ACT：CVAE 潜风格 z + Transformer</text>')
    parts.append('  <text x="344" y="116" text-anchor="middle" font-size="11.5" fill="#334155">Diffusion Policy：K 步去噪网络</text>')
    parts.append('  <text x="344" y="136" text-anchor="middle" font-size="11.5" fill="#334155">VLA：VLM 主干 + Flow/Diffusion 头</text>')
    parts.append('  <rect x="244" y="149" width="200" height="28" rx="5" fill="#ecfdf5" stroke="#0d9488" stroke-width="1.2"/>')
    parts.append('  <text x="344" y="167" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0f766e">一次生成 T_p 步动作块 A_t:t+Tp</text>')

    # Receding horizon execution buffer
    box(508, 54, 184, 134, "#fffbeb", "#d97706", "滚动时域执行缓存", "", "#b45309")
    parts.append('  <text x="600" y="98" text-anchor="middle" font-size="11.5" fill="#334155">仅执行前 T_a 步（T_a &lt; T_p）</text>')
    parts.append('  <text x="600" y="118" text-anchor="middle" font-size="11.5" fill="#334155">或按指数加权时间集成</text>')
    parts.append('  <text x="600" y="138" text-anchor="middle" font-size="11.5" fill="#334155">抑制跨块切换边界抖动</text>')
    parts.append('  <text x="600" y="163" text-anchor="middle" font-size="11.5" font-weight="600" fill="#b45309">输出期望轨迹 x_ref / q_des</text>')

    # Bottom hybrid residual RL / MPC-WBC loop
    box(224, 232, 240, 68, "#fef2f2", "#dc2626", "混合残差 RL / 安全护栏", "Δa_RL 修正接触力 + CBF/限幅", "#b91c1c")
    box(508, 232, 184, 68, "#ecfeff", "#0d9488", "高频底层控制（200–1kHz）", "阻抗 / WBC / 关节 PD 执行", "#0f766e")
    box(28, 232, 152, 68, "#f1f5f9", "#475569", "真实物理环境与接触", "新观测与触觉回流至 O_t", "#0f172a")

    # Arrows
    parts.append('  <line x1="180" y1="83" x2="222" y2="83" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)"/>')
    parts.append('  <line x1="180" y1="161" x2="222" y2="161" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arr-purple)"/>')
    parts.append('  <line x1="464" y1="121" x2="506" y2="121" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>')
    parts.append('  <line x1="600" y1="188" x2="600" y2="230" stroke="#d97706" stroke-width="1.8" marker-end="url(#arr-amber)"/>')
    parts.append('  <line x1="464" y1="266" x2="506" y2="266" stroke="#dc2626" stroke-width="1.8" marker-end="url(#arr-red)"/>')
    parts.append('  <path d="M 508 286 L 182 286" fill="none" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>')
    parts.append('  <path d="M 104 232 L 104 198 L 104 198" fill="none" stroke="#475569" stroke-width="1.6"/>')
    parts.append('  <path d="M 28 266 L 16 266 L 16 83 L 26 83" fill="none" stroke="#64748b" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arr-gray)"/>')
    parts.append('  <text x="344" y="218" text-anchor="middle" font-size="11.5" fill="#475569">接触感知残差补偿，不破坏高层语义先验</text>')
    parts.append('  <text x="360" y="340" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">分层关键：低频模仿/VLA 决定多模态任务轨迹，高频底层与残差 RL 吸收触碰延迟与动力学失配</text>')
    parts.append('  <text x="360" y="364" text-anchor="middle" font-size="11.5" fill="#64748b">对比：纯 BC 单步预测仅保留最左到最右直连，无时间集成与残差闭环，极易因协变量偏移越界</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "dp_vla_multimodal_mse_vs_diffusion.svg": build_multimodal_mse_vs_diffusion_svg(),
        "dp_vla_action_chunk_architecture.svg": build_action_chunk_architecture_svg(),
    }
    for name, svg in outputs.items():
        out_path = FIG_DIR / name
        out_path.write_text(svg, encoding="utf-8")
        print(f"Generated {out_path}")


if __name__ == "__main__":
    main()
