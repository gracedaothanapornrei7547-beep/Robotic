"""生成旋量理论与指数积 PoE 正运动学专题的精准矢量图（720px 白底规范）。

输出至 docs/assets/figures/:
1. poe_screw_vs_dh_singularity.svg  — DH 近平行轴奇异跳变 vs PoE 平滑旋量参数化
2. poe_2r_space_vs_body_twist.svg   — 2R 算例零位 M 与变形构型下的 Space/Body 旋量几何
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent.parent
FIG_DIR = ROOT_DIR / "docs" / "assets" / "figures"

FONT_FAMILY = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', sans-serif"


def _defs() -> str:
    colors = [
        ("arr-slate", "#475569"),
        ("arr-blue", "#2563eb"),
        ("arr-teal", "#0d9488"),
        ("arr-purple", "#6d28d9"),
        ("arr-amber", "#d97706"),
        ("arr-red", "#dc2626"),
    ]
    out = ["  <defs>"]
    for mid, col in colors:
        out.append(
            f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
            f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">'
            f'<path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{col}"/></marker>'
        )
    out.append("  </defs>")
    return "\n".join(out)


def build_screw_vs_dh_svg() -> str:
    w, h = 720, 355
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: {FONT_FAMILY};">',
        _defs(),
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>',
        '  <line x1="360" y1="16" x2="360" y2="338" stroke="#e2e8f0" stroke-width="1.4" stroke-dasharray="5,5"/>',
        # Titles
        '  <text x="180" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">DH 约定的近平行轴跳变奇异</text>',
        '  <text x="540" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">PoE 全局旋量参数化（无局部奇异）</text>',
    ]

    # Left panel: DH common normal jumps along z axis when z1 tilts slightly
    # z0 vertical at x=105, y from 270 to 65
    parts.append('  <line x1="105" y1="272" x2="105" y2="66" stroke="#2563eb" stroke-width="2.2" marker-end="url(#arr-blue)"/>')
    parts.append('  <text x="105" y="56" text-anchor="middle" font-size="12.5" font-weight="700" fill="#2563eb">z0</text>')
    # z1 tilted slightly forward/right in 2D projection
    parts.append('  <line x1="210" y1="272" x2="232" y2="66" stroke="#dc2626" stroke-width="2.2" marker-end="url(#arr-red)"/>')
    parts.append('  <text x="235" y="58" text-anchor="start" font-size="12.5" font-weight="700" fill="#dc2626">z1 (偏斜 0.5 deg)</text>')
    # Nominal common normal at y=185 (when parallel)
    parts.append('  <line x1="105" y1="185" x2="218" y2="185" stroke="#94a3b8" stroke-width="1.5" stroke-dasharray="4,4"/>')
    parts.append('  <circle cx="105" cy="185" r="3.5" fill="#475569"/>')
    parts.append('  <text x="92" y="189" text-anchor="end" font-size="12" fill="#475569">名义 O1</text>')
    # Shifted common normal jumping to y=96
    parts.append('  <line x1="105" y1="96" x2="229" y2="96" stroke="#dc2626" stroke-width="2.0" marker-end="url(#arr-red)"/>')
    parts.append('  <circle cx="105" cy="96" r="4" fill="#dc2626"/>')
    parts.append('  <text x="167" y="88" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">公法线 x1 剧烈上窜</text>')
    # Offset jump arrow d1
    parts.append('  <line x1="120" y1="183" x2="120" y2="100" stroke="#d97706" stroke-width="1.8" marker-end="url(#arr-amber)"/>')
    parts.append('  <text x="128" y="145" text-anchor="start" font-size="12" font-weight="700" fill="#d97706">d1 跳变数米</text>')
    # Left summary box
    parts.append('  <rect x="22" y="284" width="316" height="52" rx="7" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.2"/>')
    parts.append('  <text x="180" y="305" text-anchor="middle" font-size="12" fill="#991b1b">公差引起轻微不平行时，公法线交点趋于无穷远</text>')
    parts.append('  <text x="180" y="324" text-anchor="middle" font-size="12" fill="#991b1b">导致 DH 参数 d 与连杆坐标系位置不连续</text>')

    # Right panel: PoE global frame {s} and screw axis S_i + home pose M
    ox, oy = 425, 232
    parts.append(f'  <line x1="{ox}" y1="{oy}" x2="{ox + 58}" y2="{oy}" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')
    parts.append(f'  <line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - 54}" stroke="#475569" stroke-width="1.8" marker-end="url(#arr-slate)"/>')
    parts.append(f'  <circle cx="{ox}" cy="{oy}" r="4" fill="#0f172a"/>')
    parts.append(f'  <text x="{ox}" y="{oy + 18}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">全局基座 {chr(123)}s{chr(125)}</text>')
    parts.append(f'  <text x="{ox + 62}" y="{oy + 4}" text-anchor="start" font-size="12" fill="#475569">x</text>')
    parts.append(f'  <text x="{ox - 8}" y="{oy - 52}" text-anchor="end" font-size="12" fill="#475569">z</text>')

    # Anchor point q2 and axis w2
    qx, qy = 550, 170
    parts.append(f'  <line x1="538" y1="258" x2="564" y2="74" stroke="#6d28d9" stroke-width="2.2" marker-end="url(#arr-purple)"/>')
    parts.append(f'  <circle cx="{qx}" cy="{qy}" r="4.5" fill="#0d9488"/>')
    parts.append(f'  <line x1="{ox}" y1="{oy}" x2="{qx - 5}" y2="{qy + 4}" stroke="#0d9488" stroke-width="1.7" stroke-dasharray="4,3" marker-end="url(#arr-teal)"/>')
    parts.append('  <text x="486" y="190" text-anchor="middle" font-size="12" font-weight="700" fill="#0d9488">位置 q_i</text>')
    parts.append('  <text x="572" y="84" text-anchor="start" font-size="12.5" font-weight="700" fill="#6d28d9">单位轴 w_i</text>')
    parts.append('  <text x="560" y="176" text-anchor="start" font-size="12" fill="#0f172a">v_i = -w_i x q_i</text>')

    # Home pose M box
    parts.append('  <rect x="615" y="110" width="76" height="44" rx="6" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>')
    parts.append('  <text x="653" y="129" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">零位 M</text>')
    parts.append('  <text x="653" y="146" text-anchor="middle" font-size="11.5" fill="#1e40af">T(0)</text>')

    # Right summary box
    parts.append('  <rect x="382" y="284" width="316" height="52" rx="7" fill="#ecfdf5" stroke="#6ee7b7" stroke-width="1.2"/>')
    parts.append('  <text x="540" y="305" text-anchor="middle" font-size="12" fill="#065f46">仅需各轴全局方向 w_i、轴上任一点 q_i 与零位 M</text>')
    parts.append('  <text x="540" y="324" text-anchor="middle" font-size="12" fill="#065f46">轴向微偏时旋量 S_i = [v_i; w_i] 平滑连续变化</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def build_2r_twist_svg() -> str:
    w, h = 720, 360
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'style="font-family: {FONT_FAMILY};">',
        _defs(),
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.2"/>',
        '  <line x1="360" y1="16" x2="360" y2="344" stroke="#e2e8f0" stroke-width="1.4" stroke-dasharray="5,5"/>',
        '  <text x="180" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">零位 M 与初始旋量 (q = [0, 0])</text>',
        '  <text x="540" y="30" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">运动后构型 (q = [90 deg, -90 deg])</text>',
    ]

    # Left panel: Home configuration M, L1=0.5, L2=0.4 -> total 0.9
    # Scale: 260 px per 1.0 m; origin at (56, 200)
    ox1, oy1, sc1 = 56.0, 205.0, 260.0
    p1x = ox1 + 0.5 * sc1   # 186
    pex = ox1 + 0.9 * sc1   # 290
    parts.append(f'  <line x1="32" y1="{oy1}" x2="328" y2="{oy1}" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arr-slate)"/>')
    parts.append(f'  <line x1="{ox1}" y1="265" x2="{ox1}" y2="75" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arr-slate)"/>')
    parts.append(f'  <line x1="{ox1}" y1="{oy1}" x2="{p1x}" y2="{oy1}" stroke="#2563eb" stroke-width="5" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{p1x}" y1="{oy1}" x2="{pex}" y2="{oy1}" stroke="#0d9488" stroke-width="5" stroke-linecap="round"/>')
    parts.append(f'  <circle cx="{ox1}" cy="{oy1}" r="5.5" fill="#1e293b"/>')
    parts.append(f'  <circle cx="{p1x}" cy="{oy1}" r="5.5" fill="#6d28d9"/>')
    parts.append(f'  <circle cx="{pex}" cy="{oy1}" r="5" fill="#d97706"/>')

    # Labels in left panel
    parts.append(f'  <text x="{ox1}" y="{oy1 + 22}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">O0 (0,0)</text>')
    parts.append(f'  <text x="{p1x}" y="{oy1 + 22}" text-anchor="middle" font-size="12" font-weight="700" fill="#6d28d9">J2 (0.5,0)</text>')
    parts.append(f'  <text x="{pex}" y="{oy1 - 14}" text-anchor="middle" font-size="12" font-weight="700" fill="#d97706">M (0.9,0)</text>')
    # Downward tangent at origin due to S2 = [0, -0.5, 0; 0, 0, 1]
    parts.append(f'  <line x1="{ox1}" y1="{oy1 + 6}" x2="{ox1}" y2="{oy1 + 54}" stroke="#6d28d9" stroke-width="2" marker-end="url(#arr-purple)"/>')
    parts.append(f'  <text x="{ox1 + 10}" y="{oy1 + 48}" text-anchor="start" font-size="12" fill="#6d28d9">v_s2 = [0, -0.5]</text>')

    parts.append('  <rect x="24" y="274" width="312" height="62" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="180" y="296" text-anchor="middle" font-size="12" fill="#1e293b">S1 = [0, 0, 0; 0, 0, 1],  S2 = [0, -0.5, 0; 0, 0, 1]</text>')
    parts.append('  <text x="180" y="319" text-anchor="middle" font-size="12" fill="#0d9488">B1 = [0, 0.9, 0; 0, 0, 1],  B2 = [0, 0.4, 0; 0, 0, 1]</text>')

    # Right panel: Displaced configuration q = [90 deg, -90 deg]
    # p0=(0,0), p1=(0,0.5), pe=(0.4,0.5). Scale 230 px/m, origin at (440, 240)
    ox2, oy2, sc2 = 450.0, 232.0, 220.0
    p1_x, p1_y = ox2, oy2 - 0.5 * sc2          # (450, 122)
    pe_x, pe_y = ox2 + 0.4 * sc2, oy2 - 0.5 * sc2  # (538, 122)

    parts.append(f'  <line x1="395" y1="{oy2}" x2="670" y2="{oy2}" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arr-slate)"/>')
    parts.append(f'  <line x1="{ox2}" y1="262" x2="{ox2}" y2="68" stroke="#cbd5e1" stroke-width="1.2" marker-end="url(#arr-slate)"/>')
    parts.append(f'  <line x1="{ox2}" y1="{oy2}" x2="{p1_x}" y2="{p1_y}" stroke="#2563eb" stroke-width="5" stroke-linecap="round"/>')
    parts.append(f'  <line x1="{p1_x}" y1="{p1_y}" x2="{pe_x}" y2="{pe_y}" stroke="#0d9488" stroke-width="5" stroke-linecap="round"/>')
    parts.append(f'  <circle cx="{ox2}" cy="{oy2}" r="5.5" fill="#1e293b"/>')
    parts.append(f'  <circle cx="{p1_x}" cy="{p1_y}" r="5.5" fill="#6d28d9"/>')
    parts.append(f'  <circle cx="{pe_x}" cy="{pe_y}" r="5" fill="#d97706"/>')

    # Space Jacobian col 2 linear part: [0.5, 0] at origin (red/purple)
    parts.append(f'  <line x1="{ox2 + 6}" y1="{oy2}" x2="{ox2 + 82}" y2="{oy2}" stroke="#6d28d9" stroke-width="2.2" marker-end="url(#arr-purple)"/>')
    parts.append(f'  <text x="{ox2 + 44}" y="{oy2 + 18}" text-anchor="middle" font-size="12" font-weight="700" fill="#6d28d9">J_s2 线量 [0.5, 0]</text>')

    # End-effector velocity from J2: J_LWA,2 = R * J_b2 = [0, 0.4] upward at pe (teal/amber)
    parts.append(f'  <line x1="{pe_x}" y1="{pe_y - 6}" x2="{pe_x}" y2="{pe_y - 62}" stroke="#0d9488" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    parts.append(f'  <text x="{pe_x + 10}" y="{pe_y - 36}" text-anchor="start" font-size="12" font-weight="700" fill="#0d9488">v_e2 = [0, 0.4]</text>')
    parts.append(f'  <text x="{pe_x + 8}" y="{pe_y + 18}" text-anchor="start" font-size="12" fill="#0f172a">p_e (0.4, 0.5)</text>')
    parts.append(f'  <text x="{p1_x - 10}" y="{p1_y - 8}" text-anchor="end" font-size="12" fill="#6d28d9">J2 (0, 0.5)</text>')

    parts.append('  <rect x="384" y="274" width="312" height="62" rx="7" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>')
    parts.append('  <text x="540" y="296" text-anchor="middle" font-size="12" fill="#6d28d9">J_s 第2列在基座原点度量刚体速度 [0.5, 0]</text>')
    parts.append('  <text x="540" y="319" text-anchor="middle" font-size="12" fill="#0d9488">J_LWA 第2列 = J_s - [p_e]x w_s = [0, 0.4]</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    p1 = FIG_DIR / "poe_screw_vs_dh_singularity.svg"
    p2 = FIG_DIR / "poe_2r_space_vs_body_twist.svg"
    p1.write_text(build_screw_vs_dh_svg(), encoding="utf-8")
    p2.write_text(build_2r_twist_svg(), encoding="utf-8")
    print("Generated:", p1, p2)


if __name__ == "__main__":
    main()
