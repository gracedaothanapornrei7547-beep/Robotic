#!/usr/bin/env python3
"""Generate all 6 self-balancing bicycle SVG figures aligned with TC264 firmware.

Standards enforced:
- Canvas width: 920 px (940 px for timing diagram), clean slate/indigo/teal/amber palette
- Explicit font-size >= 12px on every <text> element
- Zero text overlap, zero out-of-bounds text, zero vertical divider crossing
- All curves and key points computed directly with NumPy from TC264 source parameters
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parents[2] / "docs" / "assets" / "figures"
FONT = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"

G = 9.80665
L_WB = 0.205

C_BG = "#f8fafc"
C_BORDER = "#cbd5e1"
C_PANEL = "#ffffff"
C_PANEL_BORDER = "#e2e8f0"
C_GRID = "#e2e8f0"
C_AXIS = "#475569"
C_TEXT = "#0f172a"
C_SUB = "#334155"
C_MUTED = "#64748b"

C_INDIGO = "#6d28d9"
C_INDIGO_BG = "#f5f3ff"
C_INDIGO_BD = "#c4b5fd"
C_INDIGO_DK = "#4c1d95"

C_BLUE = "#2563eb"
C_BLUE_BG = "#eff6ff"
C_BLUE_BD = "#93c5fd"
C_BLUE_DK = "#1e40af"

C_TEAL = "#0d9488"
C_TEAL_BG = "#f0fdfa"
C_TEAL_BD = "#5eead4"
C_TEAL_DK = "#0f766e"

C_AMBER = "#d97706"
C_AMBER_BG = "#fffbeb"
C_AMBER_BD = "#fcd34d"
C_AMBER_DK = "#92400e"

C_GREEN = "#059669"
C_GREEN_BG = "#ecfdf5"
C_GREEN_DK = "#065f46"

C_RED = "#dc2626"
C_RED_BG = "#fef2f2"
C_RED_BD = "#fca5a5"
C_RED_DK = "#991b1b"


def esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def defs_block(prefix: str) -> str:
    colors = [
        ("slate", C_AXIS),
        ("blue", C_BLUE),
        ("teal", C_TEAL),
        ("indigo", C_INDIGO),
        ("amber", C_AMBER),
        ("green", C_GREEN),
        ("red", C_RED),
    ]
    markers = [
        f'    <marker id="{prefix}-{name}" viewBox="0 0 10 10" refX="8.5" refY="5" '
        f'markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse">'
        f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{col}"/></marker>'
        for name, col in colors
    ]
    return "  <defs>\n" + "\n".join(markers) + "\n  </defs>"


def header(w: int, h: int, prefix: str, title: str, badge: str | None = None, badge_red: bool = False) -> list[str]:
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: {FONT};">',
        defs_block(prefix),
        f'  <rect x="4" y="4" width="{w - 8}" height="{h - 8}" rx="12" fill="{C_BG}" stroke="{C_BORDER}" stroke-width="1.4"/>',
        f'  <text x="26" y="34" font-size="16.5" font-weight="700" fill="{C_TEXT}">{esc(title)}</text>',
    ]
    if badge:
        if badge_red:
            lines.append(f'  <rect x="{w - 270}" y="14" width="246" height="28" rx="6" fill="{C_RED_BG}" stroke="{C_RED_BD}" stroke-width="1.2"/>')
            lines.append(f'  <text x="{w - 147}" y="32" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_RED_DK}">{esc(badge)}</text>')
        else:
            lines.append(f'  <text x="{w - 26}" y="34" text-anchor="end" font-size="12.5" fill="{C_MUTED}">{esc(badge)}</text>')
    return lines


def polyline_pts(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))


def gen_three_loop_arch() -> str:
    W, H = 920, 410
    s = header(
        W, H, "bk3",
        "无飞轮自平衡单车：三环串级平衡与独立速度闭环架构（TC264）",
        "10ms 航向 → 5ms 角度 → 1ms 角速度",
    )

    # 横向通道面板
    s.append(f'  <rect x="20" y="52" width="880" height="184" rx="10" fill="{C_BLUE_BG}" stroke="{C_BLUE_BD}" stroke-width="1.2"/>')
    s.append(f'  <rect x="34" y="62" width="386" height="24" rx="5" fill="#dbeafe"/>')
    s.append(f'  <text x="44" y="79" font-size="13" font-weight="700" fill="{C_BLUE_DK}">横向通道（三环串级）：航向 → 倾角 → 角速度 → 舵机</text>')

    # 节点 y=104..160 (中心 132)
    cy = 132
    s.append(f'  <text x="64" y="{cy + 4}" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_BLUE_DK}">g_yaw_ref</text>')
    s.append(f'  <line x1="100" y1="{cy}" x2="119" y2="{cy}" stroke="{C_BLUE}" stroke-width="1.8" marker-end="url(#bk3-blue)"/>')

    # Steering_Control
    s.append(f'  <rect x="122" y="102" width="144" height="60" rx="8" fill="{C_PANEL}" stroke="{C_BLUE}" stroke-width="1.5"/>')
    s.append(f'  <text x="194" y="124" text-anchor="middle" font-size="13" font-weight="700" fill="{C_BLUE_DK}">转向外环 (10ms)</text>')
    s.append(f'  <text x="194" y="142" text-anchor="middle" font-size="12" fill="{C_SUB}">Steering_Control</text>')
    s.append(f'  <text x="194" y="156" text-anchor="middle" font-size="12" fill="{C_MUTED}">Steer_Step + wrap</text>')

    # steer_lean -> sum
    s.append(f'  <line x1="266" y1="{cy}" x2="313" y2="{cy}" stroke="{C_AMBER}" stroke-width="1.8" marker-end="url(#bk3-amber)"/>')
    s.append(f'  <text x="290" y="122" text-anchor="middle" font-size="12" font-weight="700" fill="{C_AMBER_DK}">lean</text>')

    s.append(f'  <circle cx="328" cy="{cy}" r="13" fill="{C_PANEL}" stroke="{C_AMBER}" stroke-width="1.6"/>')
    s.append(f'  <text x="328" y="{cy + 4}" text-anchor="middle" font-size="13.5" font-weight="700" fill="{C_AMBER_DK}">+</text>')
    s.append(f'  <text x="328" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">g_lean_ff</text>')
    s.append(f'  <line x1="328" y1="101" x2="328" y2="117" stroke="{C_INDIGO}" stroke-width="1.6" marker-end="url(#bk3-indigo)"/>')

    s.append(f'  <line x1="341" y1="{cy}" x2="371" y2="{cy}" stroke="{C_BLUE}" stroke-width="1.8" marker-end="url(#bk3-blue)"/>')
    s.append(f'  <text x="357" y="152" text-anchor="middle" font-size="12" fill="{C_MUTED}">±14°~16°</text>')

    # Angle_Loop_Control
    s.append(f'  <rect x="374" y="102" width="144" height="60" rx="8" fill="{C_PANEL}" stroke="{C_BLUE}" stroke-width="1.5"/>')
    s.append(f'  <text x="446" y="124" text-anchor="middle" font-size="13" font-weight="700" fill="{C_BLUE_DK}">角度中环 (5ms)</text>')
    s.append(f'  <text x="446" y="142" text-anchor="middle" font-size="12" fill="{C_SUB}">Angle_Loop_Control</text>')
    s.append(f'  <text x="446" y="156" text-anchor="middle" font-size="12" fill="{C_MUTED}">扣 LingDian 零点</text>')

    # target_rate -> Gyro
    s.append(f'  <line x1="518" y1="{cy}" x2="554" y2="{cy}" stroke="{C_BLUE}" stroke-width="1.8" marker-end="url(#bk3-blue)"/>')
    s.append(f'  <text x="536" y="121" text-anchor="middle" font-size="12" fill="{C_BLUE_DK}">ω*</text>')

    # Gyro_Loop_Control
    s.append(f'  <rect x="557" y="102" width="146" height="60" rx="8" fill="{C_PANEL}" stroke="{C_INDIGO}" stroke-width="1.7"/>')
    s.append(f'  <text x="630" y="124" text-anchor="middle" font-size="13" font-weight="700" fill="{C_INDIGO_DK}">角速度内环 (1ms)</text>')
    s.append(f'  <text x="630" y="142" text-anchor="middle" font-size="12" fill="{C_SUB}">Gyro_Loop_Control</text>')
    s.append(f'  <text x="630" y="156" text-anchor="middle" font-size="12" fill="{C_MUTED}">LPF 0.70 · ±30°/35°</text>')

    # g_steer_ff -> sum -> Servo
    s.append(f'  <line x1="703" y1="{cy}" x2="727" y2="{cy}" stroke="{C_INDIGO}" stroke-width="1.8" marker-end="url(#bk3-indigo)"/>')
    s.append(f'  <circle cx="741" cy="{cy}" r="12" fill="{C_PANEL}" stroke="{C_INDIGO}" stroke-width="1.6"/>')
    s.append(f'  <text x="741" y="{cy + 4}" text-anchor="middle" font-size="13" font-weight="700" fill="{C_INDIGO_DK}">+</text>')
    s.append(f'  <text x="741" y="96" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">g_steer_ff</text>')
    s.append(f'  <line x1="741" y1="101" x2="741" y2="118" stroke="{C_INDIGO}" stroke-width="1.6" marker-end="url(#bk3-indigo)"/>')
    s.append(f'  <line x1="753" y1="{cy}" x2="770" y2="{cy}" stroke="{C_AMBER}" stroke-width="1.8" marker-end="url(#bk3-amber)"/>')

    # Servo
    s.append(f'  <rect x="773" y="100" width="114" height="64" rx="8" fill="{C_AMBER_BG}" stroke="{C_AMBER}" stroke-width="1.6"/>')
    s.append(f'  <text x="830" y="121" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_AMBER_DK}">200Hz 数字舵机</text>')
    s.append(f'  <text x="830" y="139" text-anchor="middle" font-size="12" fill="{C_SUB}">中位 92.5°</text>')
    s.append(f'  <text x="830" y="155" text-anchor="middle" font-size="12" fill="{C_AMBER_DK}">[37.5°, 147.5°]</text>')

    # IMU 反馈总线
    s.append(f'  <path d="M 830 164 L 830 202 L 194 202 L 194 165" fill="none" stroke="{C_AXIS}" stroke-width="1.4" stroke-dasharray="4,3" marker-end="url(#bk3-slate)"/>')
    s.append(f'  <line x1="446" y1="202" x2="446" y2="165" stroke="{C_AXIS}" stroke-width="1.4" marker-end="url(#bk3-slate)"/>')
    s.append(f'  <line x1="630" y1="202" x2="630" y2="165" stroke="{C_AXIS}" stroke-width="1.4" marker-end="url(#bk3-slate)"/>')
    s.append(f'  <rect x="278" y="191" width="466" height="24" rx="5" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>')
    s.append(f'  <text x="511" y="207" text-anchor="middle" font-size="12" fill="{C_SUB}">IMU660RB (SPI0, 1ms Mahony)：倾斜补偿 yaw · pitch_show · pitch_rate</text>')

    # 纵向动力通道面板
    s.append(f'  <rect x="20" y="250" width="880" height="142" rx="10" fill="{C_TEAL_BG}" stroke="{C_TEAL_BD}" stroke-width="1.2"/>')
    s.append(f'  <rect x="34" y="260" width="388" height="24" rx="5" fill="#ccfbf1"/>')
    s.append(f'  <text x="44" y="277" font-size="13" font-weight="700" fill="{C_TEAL_DK}">纵向通道（100 Hz / 10 ms）：独立速度闭环与里程推算</text>')

    ly = 324
    s.append(f'  <rect x="38" y="297" width="150" height="54" rx="8" fill="{C_PANEL}" stroke="{C_TEAL}" stroke-width="1.4"/>')
    s.append(f'  <text x="113" y="319" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEAL_DK}">Subject_Tasks</text>')
    s.append(f'  <text x="113" y="338" text-anchor="middle" font-size="12" fill="{C_SUB}">斜坡 speed_ref</text>')

    s.append(f'  <line x1="188" y1="{ly}" x2="233" y2="{ly}" stroke="{C_TEAL}" stroke-width="1.8" marker-end="url(#bk3-teal)"/>')
    s.append(f'  <text x="210" y="314" text-anchor="middle" font-size="12" fill="{C_TEAL_DK}">ref</text>')

    s.append(f'  <rect x="236" y="297" width="188" height="54" rx="8" fill="{C_PANEL}" stroke="{C_TEAL}" stroke-width="1.5"/>')
    s.append(f'  <text x="330" y="319" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEAL_DK}">Speed_Loop_Control</text>')
    s.append(f'  <text x="330" y="338" text-anchor="middle" font-size="12" fill="{C_SUB}">死区 2.0 · 条件抗饱和</text>')

    s.append(f'  <line x1="424" y1="{ly}" x2="482" y2="{ly}" stroke="{C_TEAL}" stroke-width="1.8" marker-end="url(#bk3-teal)"/>')
    s.append(f'  <text x="453" y="314" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEAL_DK}">±10000</text>')

    s.append(f'  <rect x="485" y="297" width="194" height="54" rx="8" fill="{C_GREEN_BG}" stroke="{C_GREEN}" stroke-width="1.5"/>')
    s.append(f'  <text x="582" y="319" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_GREEN_DK}">双路无刷电调 (UART3)</text>')
    s.append(f'  <text x="582" y="338" text-anchor="middle" font-size="12" fill="{C_SUB}">460800bps · 200ms 心跳</text>')

    # 速度回传 -> Map_Nav & Speed_Loop
    s.append(f'  <path d="M 582 351 L 582 376 L 330 376 L 330 354" fill="none" stroke="{C_AXIS}" stroke-width="1.4" marker-end="url(#bk3-slate)"/>')
    s.append(f'  <rect x="358" y="364" width="196" height="22" rx="4" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>')
    s.append(f'  <text x="456" y="379" text-anchor="middle" font-size="12" fill="{C_SUB}">回传脉冲 (285 counts/cm)</text>')

    # 1/v^2 调度提示卡片
    s.append(f'  <rect x="706" y="294" width="178" height="74" rx="8" fill="{C_AMBER_BG}" stroke="{C_AMBER}" stroke-width="1.3"/>')
    s.append(f'  <text x="795" y="315" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_AMBER_DK}">前向车速 v 支撑平衡</text>')
    s.append(f'  <text x="795" y="335" text-anchor="middle" font-size="12" fill="{C_SUB}">Kcrit(v) = g·L / v²</text>')
    s.append(f'  <text x="795" y="355" text-anchor="middle" font-size="12" fill="{C_AMBER_DK}">裕度 2.7× 调度内环增益</text>')
    s.append(f'  <line x1="795" y1="294" x2="795" y2="239" stroke="{C_AMBER}" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#bk3-amber)"/>')

    s.append("</svg>")
    return "\n".join(s)


def gen_angle_loop_pipeline() -> str:
    W, H = 920, 355
    s = header(
        W, H, "ba",
        "角度中环 (5ms) + 角速度内环 (1ms) 信号链与限幅边界",
        "ATOM2_CH1_P33_5 · 200Hz PWM",
    )

    # 4 个主串联模块 y=66..176
    cards = [
        (24, 196, C_INDIGO_BG, C_INDIGO, C_INDIGO_DK, "1. 倾角合成限幅", "steer_lean + g_lean_ff", "Control_CombineLean", "2.0° + 4.0° = +6.0°"),
        (248, 204, C_BLUE_BG, C_BLUE, C_BLUE_DK, "2. 角度中环 (5ms)", "e = total - (pitch - LD)", "Kp=10.5 · 分离25°/死区0.15°", "e=+4.0° → ω*=+42.0 dps"),
        (480, 204, C_TEAL_BG, C_TEAL, C_TEAL_DK, "3. 角速度内环 (1ms)", "LPF α=0.70 (≈68Hz)", "Kp=0.08 · 测量微分", "ω=10 → out=-2.56°"),
        (712, 184, C_AMBER_BG, C_AMBER, C_AMBER_DK, "4. 舵机合成硬界", "out + g_steer_ff + 92.5°", "Angle_Limit [37.5, 147.5]", "89.94° → duty=2998"),
    ]
    for cx, cw, bg, bd, fg, t1, t2, t3, t4 in cards:
        s.append(f'  <rect x="{cx}" y="66" width="{cw}" height="110" rx="9" fill="{bg}" stroke="{bd}" stroke-width="1.6"/>')
        s.append(f'  <text x="{cx + cw / 2:.1f}" y="91" text-anchor="middle" font-size="13.5" font-weight="700" fill="{fg}">{esc(t1)}</text>')
        s.append(f'  <text x="{cx + cw / 2:.1f}" y="114" text-anchor="middle" font-size="12" fill="{C_SUB}">{esc(t2)}</text>')
        s.append(f'  <text x="{cx + cw / 2:.1f}" y="136" text-anchor="middle" font-size="12" fill="{C_MUTED}">{esc(t3)}</text>')
        s.append(f'  <text x="{cx + cw / 2:.1f}" y="160" text-anchor="middle" font-size="12" font-weight="700" fill="{fg}">{esc(t4)}</text>')

    for x0, x1, col, mk in [
        (220, 245, C_INDIGO, "indigo"),
        (452, 477, C_BLUE, "blue"),
        (684, 709, C_TEAL, "teal"),
    ]:
        s.append(f'  <line x1="{x0}" y1="121" x2="{x1}" y2="121" stroke="{col}" stroke-width="2" marker-end="url(#ba-{mk})"/>')

    # 下半区左侧：单拍算例条件
    s.append(f'  <rect x="24" y="204" width="428" height="128" rx="9" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1.3"/>')
    s.append(f'  <text x="42" y="229" font-size="13.5" font-weight="700" fill="{C_TEXT}">单拍数值验算条件（科一初始增益，g_steer_ff = 0°）</text>')
    s.append(f'  <text x="38" y="253" font-size="12" fill="{C_SUB}">• pitch_show=7.0°, LingDian=5.0° ⇒ corrected=2.0°</text>')
    s.append(f'  <text x="38" y="276" font-size="12" fill="{C_SUB}">• e=6.0°-2.0°=+4.0° ⇒ ω*=10.5×4.0=+42.0 dps</text>')
    s.append(f'  <text x="38" y="299" font-size="12" fill="{C_SUB}">• ω=10 dps ⇒ err=32.0 ⇒ out=-(0.08×32)=-2.56°</text>')
    s.append(f'  <text x="38" y="320" font-size="12" font-weight="700" fill="{C_AMBER_DK}">• 89.94° → duty = 2998.7（uint32 取整 2998）</text>')

    # 下半区右侧：两级限幅缓冲条
    s.append(f'  <rect x="476" y="204" width="420" height="128" rx="9" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1.3"/>')
    s.append(f'  <text x="686" y="229" text-anchor="middle" font-size="13.5" font-weight="700" fill="{C_TEXT}">两级舵机偏角限幅（相对中位 92.5°）</text>')

    # 硬件硬界 ±55° -> bar x=506..866 (width=360)
    bx, bw = 506, 360
    s.append(f'  <rect x="{bx}" y="246" width="{bw}" height="20" rx="5" fill="#ede9fe" stroke="{C_INDIGO}" stroke-width="1.2"/>')
    # 软限幅 ±30° -> 60/110 * 360 = 196.4 px centered
    sw = 360.0 * (60.0 / 110.0)
    sx = bx + 0.5 * (bw - sw)
    s.append(f'  <rect x="{sx:.1f}" y="246" width="{sw:.1f}" height="20" rx="4" fill="#fef3c7" stroke="{C_AMBER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{bx}" y="284" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">37.5° (-55°)</text>')
    s.append(f'  <text x="686" y="284" text-anchor="middle" font-size="12" font-weight="700" fill="{C_AMBER_DK}">Gyro ±30° (科二/三 ±35°)</text>')
    s.append(f'  <text x="{bx + bw}" y="284" text-anchor="end" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">147.5° (+55°)</text>')

    # g_steer_ff 说明
    s.append(f'  <rect x="506" y="297" width="360" height="24" rx="5" fill="{C_TEAL_BG}" stroke="{C_TEAL_BD}" stroke-width="1"/>')
    s.append(f'  <text x="686" y="313" text-anchor="middle" font-size="12" fill="{C_TEAL_DK}">g_steer_ff 限幅 ±25°；叠加后总偏角仍受 ±55° 硬界保护</text>')

    s.append("</svg>")
    return "\n".join(s)


def gen_turn_radius_and_gain_schedule() -> str:
    W, H = 920, 415
    s = header(
        W, H, "bt",
        "稳态转弯半径 R = v²/(g tan θ) 与 1/v² 临界平衡增益调度",
        "g = 9.80665 m/s² · L = 0.205 m",
    )

    # 左栏：R(v, theta)
    lx, ly, lw, lh = 22, 54, 428, 298
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(a) 稳态转弯半径 R = v² / (g tan θ)</text>')

    px0, py0, pw, ph = lx + 56, ly + 44, 344, 200
    v_min, v_max = 0.8, 2.2
    r_max = 2.0

    def map_l(v, r):
        return px0 + ((v - v_min) / (v_max - v_min)) * pw, py0 + ph - (r / r_max) * ph

    for vt in [0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2]:
        gx, _ = map_l(vt, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{vt:.1f}</text>')
    for rt in [0.0, 0.5, 1.0, 1.5, 2.0]:
        _, gy = map_l(v_min, rt)
        s.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{px0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{rt:.1f}</text>')

    s.append(f'  <line x1="{px0}" y1="{py0 + ph}" x2="{px0 + pw}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 39}" text-anchor="middle" font-size="12" fill="{C_SUB}">车速 v (m/s)</text>')
    s.append(f'  <text x="{lx + 18}" y="{py0 + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="{C_SUB}" transform="rotate(-90 {lx + 18} {py0 + ph / 2:.1f})">转弯半径 R (m)</text>')

    v_arr = np.linspace(v_min, v_max, 200)
    curves = [
        (10.0, C_AMBER, "10°", (1.66, 1.88)),
        (14.0, C_TEAL, "14°(科二)", (1.84, 1.53)),
        (16.0, C_BLUE, "16°(科一)", (1.92, 1.18)),
        (20.0, C_INDIGO, "20°", (1.99, 0.90)),
    ]
    for th_deg, col, lbl, (lx_v, ly_r) in curves:
        r_arr = (v_arr**2) / (G * np.tan(np.deg2rad(th_deg)))
        mask = r_arr <= r_max
        xs, ys = map_l(v_arr[mask], r_arr[mask])
        s.append(f'  <polyline points="{polyline_pts(xs, ys)}" fill="none" stroke="{col}" stroke-width="2.2"/>')
        tx, ty = map_l(lx_v, ly_r)
        s.append(f'  <text x="{tx:.1f}" y="{ty:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="{col}">{lbl}</text>')

    # 三科目工作点
    pts = [
        (1.25, 0.90, C_BLUE, "S1(10.04°)", -6, -11, "end"),
        (1.15, 0.78, C_TEAL, "S2(9.81°)", -8, 16, "end"),
        (1.20, 1.00, C_INDIGO, "S3(8.35°)", 10, -4, "start"),
    ]
    for pv, pr, col, lbl, dx, dy, anc in pts:
        cx, cy = map_l(pv, pr)
        s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="{col}" stroke="#ffffff" stroke-width="1.3"/>')
        s.append(f'  <text x="{cx + dx:.1f}" y="{cy + dy:.1f}" text-anchor="{anc}" font-size="12" font-weight="700" fill="{col}">{lbl}</text>')

    # 中央虚线分隔
    s.append(f'  <line x1="460" y1="54" x2="460" y2="352" stroke="{C_BORDER}" stroke-width="1.1" stroke-dasharray="5,5"/>')

    # 右栏：1/v^2 临界增益调度
    rx, ry, rw, rh = 470, 54, 428, 298
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(b) 临界平衡增益 Kcrit(v) = g·L / v² 与 2.7× 调度</text>')

    qx0, qy0, qw, qh = rx + 56, ry + 44, 344, 200
    v2_min, v2_max = 0.7, 3.0
    k_max = 12.0

    def map_r(v, k):
        return qx0 + ((v - v2_min) / (v2_max - v2_min)) * qw, qy0 + qh - (k / k_max) * qh

    for vt in [0.7, 1.0, 1.5, 2.0, 2.5, 3.0]:
        gx, _ = map_r(vt, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{qy0}" x2="{gx:.1f}" y2="{qy0 + qh}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{qy0 + qh + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{vt:.1f}</text>')
    for kt in [0, 3, 6, 9, 12]:
        _, gy = map_r(v2_min, kt)
        s.append(f'  <line x1="{qx0}" y1="{gy:.1f}" x2="{qx0 + qw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{qx0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{kt}</text>')

    s.append(f'  <line x1="{qx0}" y1="{qy0 + qh}" x2="{qx0 + qw}" y2="{qy0 + qh}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <line x1="{qx0}" y1="{qy0}" x2="{qx0}" y2="{qy0 + qh}" stroke="{C_AXIS}" stroke-width="1.5"/>')
    s.append(f'  <text x="{qx0 + qw / 2:.1f}" y="{qy0 + qh + 39}" text-anchor="middle" font-size="12" fill="{C_SUB}">车速 v (m/s)</text>')
    s.append(f'  <text x="{rx + 18}" y="{qy0 + qh / 2:.1f}" text-anchor="middle" font-size="12" fill="{C_SUB}" transform="rotate(-90 {rx + 18} {qy0 + qh / 2:.1f})">等效增益 K</text>')

    v2 = np.linspace(v2_min, v2_max, 250)
    k_crit = (G * L_WB) / (v2**2)
    k_tgt = 2.7 * k_crit
    # 实际代码限幅后 Gyro.kp * Angle.kp
    t = np.clip((v2 - 0.80) / 1.80, 0.0, 1.0)
    ang_kp = 19.5 + t * (10.0 - 19.5)
    gyro_kp = np.clip(k_tgt / ang_kp, 0.055, 0.36)
    k_actual = ang_kp * gyro_kp

    # 不稳定阴影区 K < K_crit
    xs_c, ys_c = map_r(v2, k_crit)
    x_l, y_b = map_r(v2_min, 0.0)
    x_r, _ = map_r(v2_max, 0.0)
    poly_uns = f"{x_l:.1f},{y_b:.1f} " + polyline_pts(xs_c, ys_c) + f" {x_r:.1f},{y_b:.1f}"
    s.append(f'  <polygon points="{poly_uns}" fill="{C_RED_BG}" opacity="0.85"/>')

    s.append(f'  <polyline points="{polyline_pts(xs_c, ys_c)}" fill="none" stroke="{C_RED}" stroke-width="2.1" stroke-dasharray="6,4"/>')
    xs_a, ys_a = map_r(v2, np.minimum(k_actual, k_max))
    s.append(f'  <polyline points="{polyline_pts(xs_a, ys_a)}" fill="none" stroke="{C_INDIGO}" stroke-width="2.5"/>')

    # 关键点
    for pv, col, lbl, ox, oy, anc in [
        (0.90, C_TEAL, "0.90m/s: K=6.70", 12, -4, "start"),
        (1.15, C_BLUE, "1.15m/s: K=4.10", 12, -8, "start"),
        (2.60, C_INDIGO, "2.60m/s: K=0.80", -6, -14, "end"),
    ]:
        tk = np.clip((pv - 0.80) / 1.80, 0.0, 1.0)
        akp = 19.5 + tk * (10.0 - 19.5)
        kv = akp * np.clip(2.7 * G * L_WB / (pv * pv * akp), 0.055, 0.36)
        cx, cy = map_r(pv, kv)
        s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.6" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        s.append(f'  <text x="{cx + ox:.1f}" y="{cy + oy:.1f}" text-anchor="{anc}" font-size="12" font-weight="700" fill="{col}">{lbl}</text>')

    s.append(f'  <text x="{qx0 + 232}" y="{qy0 + 46}" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">实装调度 Kloop</text>')
    s.append(f'  <text x="{qx0 + 14}" y="{qy0 + qh - 10}" font-size="12" font-weight="700" fill="{C_RED_DK}">K &lt; Kcrit 失稳区</text>')

    # 底部总结横条
    s.append(f'  <rect x="22" y="366" width="876" height="32" rx="7" fill="{C_INDIGO_BG}" stroke="{C_INDIGO_BD}" stroke-width="1"/>')
    s.append(f'  <text x="460" y="387" text-anchor="middle" font-size="12" font-weight="600" fill="{C_INDIGO_DK}">结论：三科目稳态弯道倾角均留有 5°~6° 裕度；1/v² 调度配合前轮转角前馈 δff = atan(L·κ) 消除弯道稳态放大。</text>')

    s.append("</svg>")
    return "\n".join(s)


def gen_multirate_timing() -> str:
    W, H = 940, 390
    s = header(
        W, H, "bm",
        "TC264 双核多速率调度时序与中断抢占架构（CPU0 + CPU1）",
        "vectabNum = 0 · 全局唯一优先级",
    )

    gx0, gw = 236, 650
    t_max = 10.0

    def tx(t: float) -> float:
        return gx0 + (t / t_max) * gw

    # 背景网格与时间轴
    s.append(f'  <rect x="20" y="54" width="900" height="276" rx="10" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    for ms in range(11):
        x = tx(ms)
        dash = ' stroke-dasharray="3,3"' if ms in (0, 5, 10) else ""
        col = C_BORDER if ms in (0, 5, 10) else C_GRID
        s.append(f'  <line x1="{x:.1f}" y1="68" x2="{x:.1f}" y2="296" stroke="{col}" stroke-width="1"{dash}/>')
        fw = "700" if ms in (0, 5, 10) else "400"
        tc = C_INDIGO_DK if ms in (0, 5, 10) else C_MUTED
        s.append(f'  <text x="{x:.1f}" y="316" text-anchor="middle" font-size="12" font-weight="{fw}" fill="{tc}">{ms}</text>')
    s.append(f'  <text x="{tx(10) + 18:.1f}" y="316" font-size="12" font-weight="700" fill="{C_SUB}">ms</text>')

    # 泳道 1: CPU0 CCU60_CH0 (1ms, Prio 35)
    y1 = 84
    s.append(f'  <text x="34" y="{y1 + 14}" font-size="12.5" font-weight="700" fill="{C_INDIGO_DK}">CPU0 CH0 (1ms · Prio 35)</text>')
    s.append(f'  <text x="34" y="{y1 + 32}" font-size="12" fill="{C_MUTED}">最高优先 · 零 UART 发送</text>')
    for ms in range(10):
        x = tx(ms)
        w_blk = 20 if ms not in (5, 9) else 24
        if ms == 5:
            s.append(f'  <rect x="{x:.1f}" y="{y1}" width="36" height="36" rx="5" fill="{C_BLUE}" opacity="0.92"/>')
            s.append(f'  <text x="{x + 18:.1f}" y="{y1 + 22}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">A+G</text>')
        elif ms == 0:
            s.append(f'  <rect x="{x:.1f}" y="{y1}" width="46" height="36" rx="5" fill="{C_INDIGO}"/>')
            s.append(f'  <text x="{x + 23:.1f}" y="{y1 + 22}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">S+A+G</text>')
        else:
            s.append(f'  <rect x="{x:.1f}" y="{y1}" width="{w_blk}" height="36" rx="5" fill="#dbeafe" stroke="{C_BLUE}" stroke-width="1.2"/>')
            s.append(f'  <text x="{x + w_blk / 2:.1f}" y="{y1 + 22}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_BLUE_DK}">G</text>')
    # t=10ms tick marker
    s.append(f'  <rect x="{tx(10):.1f}" y="{y1}" width="24" height="36" rx="5" fill="{C_INDIGO}"/>')
    s.append(f'  <text x="{tx(10) + 12:.1f}" y="{y1 + 22}" text-anchor="middle" font-size="12" font-weight="700" fill="#ffffff">S</text>')

    # 泳道 2: CPU0 CCU60_CH1 (10ms, Prio 30)
    y2 = 142
    s.append(f'  <text x="34" y="{y2 + 14}" font-size="12.5" font-weight="700" fill="{C_TEAL_DK}">CPU0 CH1 (10ms · Prio 30)</text>')
    s.append(f'  <text x="34" y="{y2 + 32}" font-size="12" fill="{C_MUTED}">可被 1ms 抢占 · 唯一 TX</text>')
    s.append(f'  <rect x="{tx(0.76):.1f}" y="{y2}" width="234" height="36" rx="6" fill="#ccfbf1" stroke="{C_TEAL}" stroke-width="1.4"/>')
    s.append(f'  <text x="{tx(0.76) + 117:.1f}" y="{y2 + 22}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEAL_DK}">邮箱/心跳/里程/状态机/Speed→TX</text>')
    s.append(f'  <text x="{tx(4.6):.1f}" y="{y2 + 22}" font-size="12" fill="{C_MUTED}">(t=1,2,3,4ms 到点时由 CH0 抢占)</text>')

    # 泳道 3: CPU0 主循环 (~20Hz)
    y3 = 200
    s.append(f'  <text x="34" y="{y3 + 14}" font-size="12.5" font-weight="700" fill="{C_SUB}">CPU0 主循环 (~20Hz)</text>')
    s.append(f'  <text x="34" y="{y3 + 32}" font-size="12" fill="{C_MUTED}">IPS114 240×135 屏显</text>')
    s.append(f'  <rect x="{tx(5.6):.1f}" y="{y3}" width="170" height="36" rx="6" fill="#f1f5f9" stroke="{C_BORDER}" stroke-width="1.3"/>')
    s.append(f'  <text x="{tx(5.6) + 85:.1f}" y="{y3 + 22}" text-anchor="middle" font-size="12" fill="{C_SUB}">IPS114 刷新 (50ms 节拍)</text>')

    # 泳道 4: CPU1 (按键 + 上位机 + UART3_RX Prio 20)
    y4 = 252
    s.append(f'  <text x="34" y="{y4 + 14}" font-size="12.5" font-weight="700" fill="{C_AMBER_DK}">CPU1 + UART3_RX (Prio 20)</text>')
    s.append(f'  <text x="34" y="{y4 + 32}" font-size="12" fill="{C_MUTED}">无锁单写者邮箱投递</text>')
    s.append(f'  <rect x="{tx(0.0):.1f}" y="{y4}" width="214" height="34" rx="6" fill="{C_AMBER_BG}" stroke="{C_AMBER}" stroke-width="1.3"/>')
    s.append(f'  <text x="{tx(0.0) + 107:.1f}" y="{y4 + 21}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_AMBER_DK}">25ms 非阻塞按键扫描</text>')
    s.append(f'  <rect x="{tx(3.6):.1f}" y="{y4}" width="234" height="34" rx="6" fill="{C_INDIGO_BG}" stroke="{C_INDIGO}" stroke-width="1.3"/>')
    s.append(f'  <text x="{tx(3.6) + 117:.1f}" y="{y4 + 21}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">逐飞助手 50Hz / 8ch 调参</text>')
    s.append(f'  <rect x="{tx(7.6):.1f}" y="{y4}" width="144" height="34" rx="6" fill="{C_GREEN_BG}" stroke="{C_GREEN}" stroke-width="1.3"/>')
    s.append(f'  <text x="{tx(7.6) + 72:.1f}" y="{y4 + 21}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_GREEN_DK}">异步 RX 速度帧</text>')

    # 图例条
    s.append(f'  <rect x="20" y="342" width="900" height="34" rx="7" fill="{C_INDIGO_BG}" stroke="{C_INDIGO_BD}" stroke-width="1"/>')
    s.append(f'  <text x="470" y="363" text-anchor="middle" font-size="12" font-weight="600" fill="{C_INDIGO_DK}">图例：G = IMU+Map_Fast+摔倒消抖+Gyro(1ms)  |  A+G = 叠加 Angle(5ms)  |  S+A+G = 叠加 Steering(10ms)  |  共享量均为普通 DSPR ≤32位 volatile</text>')

    s.append("</svg>")
    return "\n".join(s)


def gen_stanley_cascade_arch() -> str:
    W, H = 920, 386
    s = header(
        W, H, "st",
        "增广 Stanley 双曲率前馈与三环平衡系统的嵌套隔离架构",
        "红线：禁止横偏反馈直写舵机",
        badge_red=True,
    )

    # 嵌套背景框
    s.append(f'  <rect x="20" y="54" width="880" height="278" rx="12" fill="{C_INDIGO_BG}" stroke="{C_INDIGO_BD}" stroke-width="1.3"/>')
    s.append(f'  <text x="36" y="76" font-size="13" font-weight="700" fill="{C_INDIGO_DK}">外层（10ms 路径层）：增广 Stanley + 单调滑窗 + 双曲率前馈</text>')

    s.append(f'  <rect x="234" y="86" width="650" height="214" rx="10" fill="{C_BLUE_BG}" stroke="{C_BLUE_BD}" stroke-width="1.3"/>')
    s.append(f'  <text x="248" y="106" font-size="12.5" font-weight="700" fill="{C_BLUE_DK}">中层 (10ms): Steer_Step + 环绕微分</text>')

    s.append(f'  <rect x="424" y="114" width="444" height="148" rx="9" fill="{C_AMBER_BG}" stroke="{C_AMBER_BD}" stroke-width="1.3"/>')
    s.append(f'  <text x="440" y="133" font-size="12.5" font-weight="700" fill="{C_AMBER_DK}">内层（5ms 角度 + 1ms 角速度）：唯一舵机控制权</text>')

    # 节点
    s.append(f'  <rect x="36" y="150" width="160" height="68" rx="8" fill="{C_PANEL}" stroke="{C_INDIGO}" stroke-width="1.6"/>')
    s.append(f'  <text x="116" y="175" text-anchor="middle" font-size="13" font-weight="700" fill="{C_INDIGO_DK}">增广 Stanley</text>')
    s.append(f'  <text x="116" y="194" text-anchor="middle" font-size="12" fill="{C_SUB}">前轴投影 · 滑窗</text>')
    s.append(f'  <text x="116" y="210" text-anchor="middle" font-size="12" fill="{C_MUTED}">ks + kv|v| · LPF</text>')

    # g_yaw_ref
    s.append(f'  <line x1="196" y1="184" x2="248" y2="184" stroke="{C_INDIGO}" stroke-width="1.8" marker-end="url(#st-indigo)"/>')
    s.append(f'  <text x="222" y="174" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">yaw*</text>')

    s.append(f'  <rect x="251" y="152" width="138" height="64" rx="8" fill="{C_PANEL}" stroke="{C_BLUE}" stroke-width="1.5"/>')
    s.append(f'  <text x="320" y="177" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_BLUE_DK}">Steering_Control</text>')
    s.append(f'  <text x="320" y="196" text-anchor="middle" font-size="12" fill="{C_SUB}">10ms · 航向 PD</text>')

    # steer_lean
    s.append(f'  <line x1="389" y1="184" x2="438" y2="184" stroke="{C_BLUE}" stroke-width="1.8" marker-end="url(#st-blue)"/>')
    s.append(f'  <text x="414" y="174" text-anchor="middle" font-size="12" font-weight="700" fill="{C_BLUE_DK}">lean</text>')

    s.append(f'  <rect x="441" y="152" width="128" height="64" rx="8" fill="{C_PANEL}" stroke="{C_AMBER}" stroke-width="1.5"/>')
    s.append(f'  <text x="505" y="177" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_AMBER_DK}">Angle_Loop</text>')
    s.append(f'  <text x="505" y="196" text-anchor="middle" font-size="12" fill="{C_SUB}">5ms · 合成限幅</text>')

    s.append(f'  <line x1="569" y1="184" x2="594" y2="184" stroke="{C_AMBER}" stroke-width="1.8" marker-end="url(#st-amber)"/>')

    s.append(f'  <rect x="597" y="152" width="118" height="64" rx="8" fill="{C_PANEL}" stroke="{C_TEAL}" stroke-width="1.6"/>')
    s.append(f'  <text x="656" y="177" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_TEAL_DK}">Gyro_Loop</text>')
    s.append(f'  <text x="656" y="196" text-anchor="middle" font-size="12" fill="{C_SUB}">1ms · 反打阻尼</text>')

    s.append(f'  <line x1="715" y1="184" x2="738" y2="184" stroke="{C_TEAL}" stroke-width="1.8" marker-end="url(#st-teal)"/>')

    s.append(f'  <rect x="741" y="152" width="112" height="64" rx="8" fill="{C_GREEN_BG}" stroke="{C_GREEN}" stroke-width="1.6"/>')
    s.append(f'  <text x="797" y="176" text-anchor="middle" font-size="12.5" font-weight="700" fill="{C_GREEN_DK}">200Hz 舵机</text>')
    s.append(f'  <text x="797" y="196" text-anchor="middle" font-size="12" fill="{C_SUB}">单车本体</text>')

    # 双曲率前馈支路 (沿上方进入)
    s.append(f'  <path d="M 116 150 L 116 124 L 505 124 L 505 149" fill="none" stroke="{C_INDIGO}" stroke-width="1.5" stroke-dasharray="5,3" marker-end="url(#st-indigo)"/>')
    s.append(f'  <rect x="200" y="112" width="214" height="22" rx="4" fill="{C_PANEL}" stroke="{C_INDIGO_BD}" stroke-width="1"/>')
    s.append(f'  <text x="307" y="127" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">g_lean_ff = atan(v²κ/g) [LPF]</text>')

    s.append(f'  <path d="M 150 150 L 150 96 L 732 96 L 732 180" fill="none" stroke="{C_TEAL}" stroke-width="1.5" stroke-dasharray="5,3" marker-end="url(#st-teal)"/>')
    s.append(f'  <rect x="576" y="84" width="256" height="22" rx="4" fill="{C_PANEL}" stroke="{C_TEAL_BD}" stroke-width="1"/>')
    s.append(f'  <text x="704" y="99" text-anchor="middle" font-size="12" font-weight="700" fill="{C_TEAL_DK}">g_steer_ff = gain·atan(Lκ) [同步 LPF]</text>')

    # 三条反馈回路
    s.append(f'  <path d="M 797 216 L 797 244 L 656 244 L 656 219" fill="none" stroke="{C_TEAL}" stroke-width="1.4" marker-end="url(#st-teal)"/>')
    s.append(f'  <path d="M 656 244 L 505 244 L 505 219" fill="none" stroke="{C_AMBER}" stroke-width="1.4" marker-end="url(#st-amber)"/>')
    s.append(f'  <rect x="520" y="233" width="260" height="21" rx="4" fill="{C_PANEL}" stroke="{C_BORDER}" stroke-width="1"/>')
    s.append(f'  <text x="650" y="248" text-anchor="middle" font-size="12" fill="{C_SUB}">1ms pitch_rate · 5ms pitch_show</text>')

    s.append(f'  <path d="M 815 216 L 815 280 L 320 280 L 320 219" fill="none" stroke="{C_BLUE}" stroke-width="1.4" marker-end="url(#st-blue)"/>')
    s.append(f'  <rect x="442" y="269" width="222" height="22" rx="4" fill="{C_PANEL}" stroke="{C_BLUE_BD}" stroke-width="1"/>')
    s.append(f'  <text x="553" y="284" text-anchor="middle" font-size="12" fill="{C_BLUE_DK}">倾斜补偿 yaw (10ms)</text>')

    s.append(f'  <path d="M 832 216 L 832 316 L 116 316 L 116 221" fill="none" stroke="{C_INDIGO}" stroke-width="1.4" marker-end="url(#st-indigo)"/>')
    s.append(f'  <rect x="330" y="305" width="320" height="22" rx="4" fill="{C_PANEL}" stroke="{C_INDIGO_BD}" stroke-width="1"/>')
    s.append(f'  <text x="490" y="320" text-anchor="middle" font-size="12" fill="{C_INDIGO_DK}">Map_Pose (x_f, y_f, yaw, v) + 坡度 cos 投影</text>')

    # 底部说明
    s.append(f'  <rect x="20" y="344" width="880" height="30" rx="7" fill="{C_RED_BG}" stroke="{C_RED_BD}" stroke-width="1"/>')
    s.append(f'  <text x="460" y="363" text-anchor="middle" font-size="12" font-weight="600" fill="{C_RED_DK}">隔离原则：仅允许经同步低通的运动学曲率前馈 g_steer_ff 叠加至舵机；横向误差反馈必须经 yaw* → lean → 平衡环传递。</text>')

    s.append("</svg>")
    return "\n".join(s)


def gen_stanley_yaw_interface() -> str:
    W, H = 920, 390
    s = header(
        W, H, "bs",
        "增广 Stanley 横偏修正曲线：低速软化 (k_s + k_v|v|) 与三科目限幅",
        "v = 1.20 m/s · ct_sign = -1",
    )

    # 左栏曲线图
    lx, ly, lw, lh = 22, 54, 428, 282
    s.append(f'  <rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{lx + 16}" y="{ly + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(a) Δyaw_ref(e) 响应曲线（含限幅钳位）</text>')

    px0, py0, pw, ph = lx + 56, ly + 42, 344, 188
    e_min, e_max = -1.5, 1.5
    ang_lim = 30.0

    def map_l(e, ang):
        return px0 + ((e - e_min) / (e_max - e_min)) * pw, py0 + ph * 0.5 - (ang / ang_lim) * (ph * 0.5)

    for et in [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]:
        gx, _ = map_l(et, 0)
        s.append(f'  <line x1="{gx:.1f}" y1="{py0}" x2="{gx:.1f}" y2="{py0 + ph}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{gx:.1f}" y="{py0 + ph + 18}" text-anchor="middle" font-size="12" fill="{C_MUTED}">{et:+.1f}</text>')
    for at in [-30, -15, 0, 15, 30]:
        _, gy = map_l(0, at)
        s.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        s.append(f'  <text x="{px0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="12" fill="{C_MUTED}">{at:+d}°</text>')

    _, y_zero = map_l(0, 0)
    x_zero, _ = map_l(0, 0)
    s.append(f'  <line x1="{px0}" y1="{y_zero:.1f}" x2="{px0 + pw}" y2="{y_zero:.1f}" stroke="{C_AXIS}" stroke-width="1.4"/>')
    s.append(f'  <line x1="{x_zero:.1f}" y1="{py0}" x2="{x_zero:.1f}" y2="{py0 + ph}" stroke="{C_AXIS}" stroke-width="1.4"/>')
    s.append(f'  <text x="{px0 + pw / 2:.1f}" y="{py0 + ph + 38}" text-anchor="middle" font-size="12" fill="{C_SUB}">前轴横向误差 e (m)</text>')

    v = 1.20
    e_arr = np.linspace(e_min, e_max, 240)
    cfgs = [
        (0.65, 0.50, 1.20, 25.0, C_BLUE, "S1 直道"),
        (0.45, 0.55, 0.50, 22.0, C_TEAL, "S2 八字"),
        (0.22, 0.55, 0.80, 14.0, C_AMBER, "S3 抗扰"),
    ]
    for k, ks, kv, lim, col, _ in cfgs:
        corr = np.clip(-np.rad2deg(np.arctan((k * e_arr) / (ks + kv * v))), -lim, lim)
        xs, ys = map_l(e_arr, corr)
        s.append(f'  <polyline points="{polyline_pts(xs, ys)}" fill="none" stroke="{col}" stroke-width="2.4"/>')

    # e = +0.25m 标记点
    for k, ks, kv, lim, col, _ in cfgs:
        ang = float(np.clip(-np.rad2deg(np.arctan((k * 0.25) / (ks + kv * v))), -lim, lim))
        cx, cy = map_l(0.25, ang)
        s.append(f'  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')

    # 科二 ±22° 虚线与科三 ±14° 虚线
    for lim, col in [(25.0, C_BLUE), (14.0, C_AMBER)]:
        for sgn in (1.0, -1.0):
            _, gy = map_l(0, sgn * lim)
            s.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0 + pw}" y2="{gy:.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="4,4" opacity="0.65"/>')

    s.append(f'  <line x1="460" y1="54" x2="460" y2="336" stroke="{C_BORDER}" stroke-width="1.1" stroke-dasharray="5,5"/>')

    # 右栏：三科目参数卡片 + 科二八字几何
    rx, ry, rw, rh = 470, 54, 428, 282
    s.append(f'  <rect x="{rx}" y="{ry}" width="{rw}" height="{rh}" rx="8" fill="{C_PANEL}" stroke="{C_PANEL_BORDER}" stroke-width="1.2"/>')
    s.append(f'  <text x="{rx + 16}" y="{ry + 24}" font-size="13.5" font-weight="700" fill="{C_TEXT}">(b) 三科目增广 Stanley 参数（e = +0.25 m 验算）</text>')

    items = [
        (C_BLUE_BG, C_BLUE_BD, C_BLUE_DK, "科一直道：K=0.65, ks=0.50, kv=1.20, lim=±25°", "Δyaw = -4.79°（高速衰减抑振，起步门限 0.35 m/s）"),
        (C_TEAL_BG, C_TEAL_BD, C_TEAL_DK, "科二八字：K=0.45, ks=0.55, kv=0.50, lim=±22°", "Δyaw = -5.59°（G¹ 圆弧 rmax=1.78m，滑窗 12）"),
        (C_AMBER_BG, C_AMBER_BD, C_AMBER_DK, "科三抗扰：K=0.22, ks=0.55, kv=0.80, lim=±14°", "Δyaw = -2.09°（坡道/草地降权 + LPF α=0.72）"),
    ]
    for idx, (bg, bd, fg, l1, l2) in enumerate(items):
        iy = ry + 40 + idx * 74
        s.append(f'  <rect x="{rx + 16}" y="{iy}" width="396" height="62" rx="7" fill="{bg}" stroke="{bd}" stroke-width="1.2"/>')
        s.append(f'  <text x="{rx + 30}" y="{iy + 24}" font-size="12.5" font-weight="700" fill="{fg}">{esc(l1)}</text>')
        s.append(f'  <text x="{rx + 30}" y="{iy + 46}" font-size="12" fill="{C_SUB}">{esc(l2)}</text>')

    s.append(f'  <text x="{rx + 214}" y="{ry + 266}" text-anchor="middle" font-size="12" font-weight="700" fill="{C_INDIGO_DK}">科二可将 S2_STANLEY_K 置 0，退化纯前馈调试</text>')

    # 底部横条
    s.append(f'  <rect x="22" y="348" width="876" height="30" rx="7" fill="{C_INDIGO_BG}" stroke="{C_INDIGO_BD}" stroke-width="1"/>')
    s.append(f'  <text x="460" y="367" text-anchor="middle" font-size="12" font-weight="600" fill="{C_INDIGO_DK}">低速保护：v &lt; min_speed_mps (0.30~0.35 m/s) 时锁定横向修正为 0°；草地颠簸段信航向、少信横偏。</text>')

    s.append("</svg>")
    return "\n".join(s)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    outputs = {
        "bike_three_loop_arch.svg": gen_three_loop_arch(),
        "bike_angle_loop_pipeline.svg": gen_angle_loop_pipeline(),
        "bike_turn_radius_lean_limit.svg": gen_turn_radius_and_gain_schedule(),
        "bike_multirate_timing.svg": gen_multirate_timing(),
        "bike_stanley_cascade_arch.svg": gen_stanley_cascade_arch(),
        "bike_stanley_yaw_interface.svg": gen_stanley_yaw_interface(),
    }
    for name, content in outputs.items():
        path = OUT_DIR / name
        path.write_text(content + "\n", encoding="utf-8")
        print(f"wrote {path.name} ({len(content)} bytes)")


if __name__ == "__main__":
    main()
