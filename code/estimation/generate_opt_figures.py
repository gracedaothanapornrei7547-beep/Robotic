"""生成四、感知与状态估计（3.优化式状态估计）精准矢量线条图（SVG）。

输出目录: docs/assets/figures/
- imu_preintegration_and_sparse_hessian.svg
  左栏: 世界系位置分解向量图 (p_i -> +v_iΔt -> +½g^wΔt² -> +R_iΔp_ij = p_j vs 真实位置差 p_j - p_i)
  右栏: 因子图块稀疏 Hessian 矩阵结构 vs 边缘化 x0 产生的稠密 Fill-in 填充
"""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent.parent
FIG_DIR = ROOT_DIR / "docs" / "assets" / "figures"

FONT_FAMILY = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"


def _defs_markers() -> str:
    markers = [
        ("arr-gray", "#64748b"),
        ("arr-blue", "#2563eb"),
        ("arr-purple", "#6d28d9"),
        ("arr-teal", "#0d9488"),
        ("arr-amber", "#d97706"),
        ("arr-dark", "#334155"),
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


def build_imu_preint_and_sparse_hessian_svg() -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" '
        f'width="920" height="440" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        '  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
    ]

    # ================= 左面板：世界系位置分解向量几何 (精确合成) =================
    parts.append('  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. IMU 预积分位移几何分解 (Δp_ij ≠ p_j - p_i)</text>')

    # 用真实的二维矢量相加验证首尾闭合:
    # p_i = (0, 0), v_i*dt = (1.6, 1.4), 0.5*g*dt^2 = (0.0, -1.0), R_i*dp = (1.8, 1.3)
    p_i = np.array([0.0, 0.0])
    v_vec = np.array([1.65, 1.45])
    g_vec = np.array([0.0, -0.95])
    rp_vec = np.array([1.75, 1.15])

    q1 = p_i + v_vec
    q2 = q1 + g_vec
    p_j = q2 + rp_vec

    # 坐标映射: world x in [-0.3, 3.8] -> [44, 424], y in [-0.3, 2.2] -> [274, 72]
    def w2px(pt: np.ndarray) -> tuple[float, float]:
        px = 46.0 + (float(pt[0]) + 0.2) / 3.9 * 372.0
        py = 278.0 - (float(pt[1]) + 0.2) / 2.4 * 204.0
        return px, py

    P0 = w2px(p_i)
    P1 = w2px(q1)
    P2 = w2px(q2)
    P3 = w2px(p_j)

    # 真实世界位置差向量 p_j - p_i (虚线底边对照)
    parts.append(f'  <line x1="{P0[0]:.1f}" y1="{P0[1]:.1f}" x2="{P3[0]:.1f}" y2="{P3[1]:.1f}" stroke="#64748b" stroke-width="2.2" stroke-dasharray="6,4" marker-end="url(#arr-gray)"/>')
    mid_tot = (0.5 * (P0[0] + P3[0]) + 28.0, 0.5 * (P0[1] + P3[1]) + 22.0)
    parts.append(f'  <text x="{mid_tot[0]:.1f}" y="{mid_tot[1]:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">总位置差 p_j - p_i</text>')

    # 分矢量 1: v_i * dt (钴蓝)
    parts.append(f'  <line x1="{P0[0]:.1f}" y1="{P0[1]:.1f}" x2="{P1[0]:.1f}" y2="{P1[1]:.1f}" stroke="#2563eb" stroke-width="2.6" marker-end="url(#arr-blue)"/>')
    parts.append(f'  <text x="{0.5*(P0[0]+P1[0]) - 14:.1f}" y="{0.5*(P0[1]+P1[1]) - 10:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#2563eb">v_i Δt_ij</text>')

    # 分矢量 2: 0.5 * g^w * dt^2 (琥珀重力落体项)
    parts.append(f'  <line x1="{P1[0]:.1f}" y1="{P1[1]:.1f}" x2="{P2[0]:.1f}" y2="{P2[1]:.1f}" stroke="#d97706" stroke-width="2.6" marker-end="url(#arr-amber)"/>')
    parts.append(f'  <text x="{P1[0] - 8:.1f}" y="{0.5*(P1[1]+P2[1]) - 4:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#b45309">½g^w Δt_ij²</text>')

    # 分矢量 3: R_i * Δp_ij (靛紫局部预积分投影项)
    parts.append(f'  <line x1="{P2[0]:.1f}" y1="{P2[1]:.1f}" x2="{P3[0]:.1f}" y2="{P3[1]:.1f}" stroke="#6d28d9" stroke-width="2.8" marker-end="url(#arr-purple)"/>')
    parts.append(f'  <text x="{0.5*(P2[0]+P3[0]) - 12:.1f}" y="{0.5*(P2[1]+P3[1]) - 14:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#6d28d9">R_i Δp_ij</text>')

    # 起点与终点节点
    parts.append(f'  <circle cx="{P0[0]:.1f}" cy="{P0[1]:.1f}" r="5.5" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <circle cx="{P3[0]:.1f}" cy="{P3[1]:.1f}" r="5.5" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{P0[0]:.1f}" y="{P0[1] + 20:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">p_i (帧 i)</text>')
    parts.append(f'  <text x="{P3[0] - 8:.1f}" y="{P3[1] - 12:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">p_j (帧 j)</text>')

    # 底部说明卡片
    parts.append('  <rect x="20" y="308" width="424" height="88" rx="8" fill="#ffffff" stroke="#ddd6fe" stroke-width="1.5"/>')
    parts.append('  <text x="34" y="330" font-size="12.5" font-weight="700" fill="#4c1d95">左乘 R_iᵀ 投影至起始局部系 B_i：</text>')
    parts.append('  <text x="34" y="352" font-size="12" fill="#1e293b">• Δp_ij = R_iᵀ(p_j - p_i - v_i Δt_ij - ½g^w Δt_ij²)</text>')
    parts.append('  <text x="34" y="375" font-size="12" font-weight="600" fill="#0f766e">• 优化更新 (R_i, v_i, p_i) 时绝不重积高频 IMU 序列</text>')

    # ================= 右面板：块稀疏 Hessian vs 边缘化 Fill-in =================
    parts.append('  <text x="688" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. 块稀疏 Hessian 结构 vs 边缘化 Fill-in</text>')

    # 左子矩阵 (4x4): 边缘化前，x0 关联 (x1, x2, x3) 星形结构
    # 存在 (0,0),(1,1),(2,2),(3,3), 相邻 (0,1),(1,2),(2,3) + 星形共视边 (0,2),(0,3)
    # 仅 (1,3) 与 (3,1) 为零
    m1_x0, m1_y0, cell = 508.0, 102.0, 34.0
    parts.append('  <text x="576" y="72" text-anchor="middle" font-size="12.5" font-weight="700" fill="#2563eb">边缘化前 H (x₀ 共视星形)</text>')
    lbls4 = ["x₀", "x₁", "x₂", "x₃"]
    before_nz = {
        (0, 0), (1, 1), (2, 2), (3, 3),
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2),
        (0, 2), (2, 0), (0, 3), (3, 0),
    }
    for idx, lb in enumerate(lbls4):
        cx = m1_x0 + (idx + 0.5) * cell
        cy = m1_y0 + (idx + 0.5) * cell + 4.0
        parts.append(f'  <text x="{cx:.1f}" y="{m1_y0 - 8:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">{lb}</text>')
        parts.append(f'  <text x="{m1_x0 - 10:.1f}" y="{cy:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{lb}</text>')

    for r in range(4):
        for c in range(4):
            rx = m1_x0 + c * cell
            ry = m1_y0 + r * cell
            if r == 0 or c == 0:
                fill = "#ede9fe" if (r, c) in before_nz else "#ffffff"
                stroke = "#8b5cf6" if (r, c) in before_nz else "#cbd5e1"
            elif (r, c) in before_nz:
                fill = "#dbeafe"
                stroke = "#2563eb"
            else:
                fill = "#ffffff"
                stroke = "#cbd5e1"
            parts.append(f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{cell - 2:.1f}" height="{cell - 2:.1f}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>')
            if (r, c) not in before_nz:
                parts.append(f'  <text x="{rx + 0.5*(cell-2):.1f}" y="{ry + 0.5*(cell-2) + 4:.1f}" text-anchor="middle" font-size="12" fill="#94a3b8">0</text>')

    # 箭头过渡
    parts.append('  <line x1="654" y1="168" x2="704" y2="168" stroke="#0d9488" stroke-width="2.4" marker-end="url(#arr-teal)"/>')
    parts.append('  <text x="679" y="156" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">消元 x₀</text>')

    # 右子矩阵 (3x3): 边缘化 x0 后，留在 (x1, x2, x3) 上的 H_prior，原本零元 (1,3)/(3,1) 变非零 Fill-in
    m2_x0, m2_y0, cell2 = 740.0, 118.0, 38.0
    parts.append('  <text x="798" y="72" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">边缘化后 H_prior</text>')
    lbls3 = ["x₁", "x₂", "x₃"]
    for idx, lb in enumerate(lbls3):
        cx = m2_x0 + (idx + 0.5) * cell2
        cy = m2_y0 + (idx + 0.5) * cell2 + 4.0
        parts.append(f'  <text x="{cx:.1f}" y="{m2_y0 - 8:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#334155">{lb}</text>')
        parts.append(f'  <text x="{m2_x0 - 10:.1f}" y="{cy:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{lb}</text>')

    for r in range(3):
        for c in range(3):
            rx = m2_x0 + c * cell2
            ry = m2_y0 + r * cell2
            is_fillin = (r == 0 and c == 2) or (r == 2 and c == 0)
            fill = "#fef3c7" if is_fillin else "#ccfbf1"
            stroke = "#d97706" if is_fillin else "#0d9488"
            parts.append(f'  <rect x="{rx:.1f}" y="{ry:.1f}" width="{cell2 - 2:.1f}" height="{cell2 - 2:.1f}" rx="4" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>')
            if is_fillin:
                parts.append(f'  <text x="{rx + 0.5*(cell2-2):.1f}" y="{ry + 0.5*(cell2-2) + 4:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#92400e">Fill</text>')

    # 图例与底部机制卡片
    parts.append('  <rect x="496" y="256" width="16" height="16" rx="3" fill="#ede9fe" stroke="#8b5cf6" stroke-width="1.2"/>')
    parts.append('  <text x="518" y="269" font-size="12" fill="#4c1d95">待消去 x₀ 块</text>')
    parts.append('  <rect x="628" y="256" width="16" height="16" rx="3" fill="#dbeafe" stroke="#2563eb" stroke-width="1.2"/>')
    parts.append('  <text x="650" y="269" font-size="12" fill="#1e40af">原始连接块</text>')
    parts.append('  <rect x="748" y="256" width="16" height="16" rx="3" fill="#fef3c7" stroke="#d97706" stroke-width="1.2"/>')
    parts.append('  <text x="770" y="269" font-size="12" font-weight="700" fill="#92400e">Fill-in 新增耦合</text>')

    parts.append('  <rect x="478" y="308" width="424" height="88" rx="8" fill="#ffffff" stroke="#99f6e4" stroke-width="1.5"/>')
    parts.append('  <text x="492" y="330" font-size="12.5" font-weight="700" fill="#0f766e">稀疏度维持与 Schur 补代偿：</text>')
    parts.append('  <text x="492" y="352" font-size="12" fill="#1e293b">• 原始链式/局部分子因子使 H = Σ JᵀWJ 保持高度块稀疏</text>')
    parts.append('  <text x="492" y="375" font-size="12" font-weight="600" fill="#b45309">• 消元 Hub 节点会通过 -H_rm H_mm⁻¹ H_mr 造成 Fill-in 稠密化</text>')

    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" fill="#334155">总结：预积分靠局部坐标系解除重积分开销；滑窗边缘化通过丢弃冗余特征点抑制 Fill-in 稠密化</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "imu_preintegration_and_sparse_hessian.svg"
    svg_text = build_imu_preint_and_sparse_hessian_svg()
    out_path.write_text(svg_text + "\n", encoding="utf-8")
    ET.parse(out_path)
    print(f"[生成并校验通过] {out_path.relative_to(ROOT_DIR)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
