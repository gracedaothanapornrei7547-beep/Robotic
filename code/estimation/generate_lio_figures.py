"""生成四、感知与状态估计（4.传感器与 LIO/VIO 工程）精准矢量线条图（SVG）。

输出目录: docs/assets/figures/
- scan_to_map_degeneracy_and_reprojection.svg
  左栏: Scan-to-Map 点面残差与走廊几何退化 (H_tt 特征分解协方差椭圆对比)
  右栏: VINS-Mono 针孔重投影残差 r_visual = z_pixel - pi(T_CW P_W) 与 4-DoF 闭环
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
        ("arr-gray", "#64748b"),
        ("arr-blue", "#2563eb"),
        ("arr-purple", "#6d28d9"),
        ("arr-teal", "#0d9488"),
        ("arr-amber", "#d97706"),
        ("arr-red", "#dc2626"),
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


def _ellipse_points(cx: float, cy: float, cov: np.ndarray, scale: float, n: int = 64) -> str:
    """由二维协方差矩阵特征分解生成 SVG polygon 坐标点集。"""
    vals, vecs = np.linalg.eigh(cov)
    vals = np.maximum(vals, 1e-6)
    thetas = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    circle = np.vstack([np.cos(thetas), np.sin(thetas)])
    radii = scale * np.sqrt(vals)[:, None]
    pts = vecs @ (radii * circle)
    return " ".join(f"{cx + pts[0, i]:.1f},{cy - pts[1, i]:.1f}" for i in range(n))


def build_scan_to_map_and_reprojection_svg() -> str:
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" '
        f'width="920" height="440" style="font-family: {FONT_FAMILY};">',
        _defs_markers(),
        '  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>',
        '  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="5,5"/>',
    ]

    # ================= 左面板：Scan-to-Map 满秩转角 vs 走廊退化 =================
    parts.append('  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">1. Scan-to-Map 点面约束与长直走廊退化</text>')

    # 子图 A (上部 y: 58..208): 正交转角结构 (满秩 H_tt)
    parts.append('  <rect x="24" y="54" width="416" height="154" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.3"/>')
    parts.append('  <text x="38" y="75" font-size="12.5" font-weight="700" fill="#0f766e">转角双墙：n₁ ⟂ n₂ ⇒ H_tt 满秩可观</text>')

    # 转角墙面 L 型
    parts.append('  <polyline points="56,102 224,102 224,192" fill="none" stroke="#1e293b" stroke-width="3.2"/>')
    # 扫描点 p_i 与法向量 n_1=[0,-1], n_2=[-1,0]
    parts.append('  <circle cx="144" cy="116" r="4.2" fill="#6d28d9"/>')
    parts.append('  <line x1="144" y1="102" x2="144" y2="128" stroke="#0d9488" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    parts.append('  <text x="152" y="130" font-size="12" font-weight="700" fill="#0f766e">n₁</text>')
    parts.append('  <circle cx="206" cy="156" r="4.2" fill="#6d28d9"/>')
    parts.append('  <line x1="224" y1="156" x2="196" y2="156" stroke="#0d9488" stroke-width="2.2" marker-end="url(#arr-teal)"/>')
    parts.append('  <text x="190" y="172" text-anchor="end" font-size="12" font-weight="700" fill="#0f766e">n₂</text>')
    parts.append('  <text x="128" y="156" text-anchor="end" font-size="12" fill="#4c1d95">rᵢ = nᵢᵀ(Rpᵢ+t-qᵢ)</text>')

    # 真实由 H_tt = 4 n1 n1^T + 4 n2 n2^T 求逆得到小而圆的不确定度椭圆
    n_corner = np.array([[0.0, -1.0], [-1.0, 0.0], [0.0, -1.0], [-1.0, 0.0]])
    H_corner = n_corner.T @ n_corner + 0.05 * np.eye(2)
    cov_corner = np.linalg.inv(H_corner)
    ell_c = _ellipse_points(348.0, 148.0, cov_corner, scale=28.0)
    parts.append(f'  <polygon points="{ell_c}" fill="#ccfbf1" fill-opacity="0.7" stroke="#0d9488" stroke-width="2.2"/>')
    parts.append('  <circle cx="348" cy="148" r="3.5" fill="#0f766e"/>')
    parts.append('  <text x="348" y="192" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">X, Y 均紧致收敛</text>')

    # 子图 B (下部 y: 222..376): 长直走廊 (n_i // +-Y, lambda_min(H_tt) -> 0)
    parts.append('  <rect x="24" y="222" width="416" height="154" rx="8" fill="#ffffff" stroke="#fecaca" stroke-width="1.3"/>')
    parts.append('  <text x="38" y="243" font-size="12.5" font-weight="700" fill="#dc2626">长直走廊：nᵢ ∥ Y 轴 ⇒ λ_min(H_tt) ≈ 0 退化</text>')

    # 上下平直走廊双墙
    parts.append('  <line x1="48" y1="266" x2="416" y2="266" stroke="#1e293b" stroke-width="3.0"/>')
    parts.append('  <line x1="48" y1="348" x2="416" y2="348" stroke="#1e293b" stroke-width="3.0"/>')

    # 法向量全指向 Y 轴
    for x_arrow in [92, 168]:
        parts.append(f'  <line x1="{x_arrow}" y1="266" x2="{x_arrow}" y2="290" stroke="#dc2626" stroke-width="2.0" marker-end="url(#arr-red)"/>')
        parts.append(f'  <line x1="{x_arrow}" y1="348" x2="{x_arrow}" y2="324" stroke="#dc2626" stroke-width="2.0" marker-end="url(#arr-red)"/>')
    parts.append('  <text x="128" y="311" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">沿走廊轴 X 无约束</text>')

    # 真实由 H_corr + 先验微正则 求逆画极扁长不确定度椭圆
    n_corr = np.array([[0.0, -1.0], [0.0, 1.0], [0.0, -1.0], [0.0, 1.0]])
    H_corr = n_corr.T @ n_corr + np.diag([0.04, 0.04])
    cov_corr = np.linalg.inv(H_corr)
    ell_corr = _ellipse_points(312.0, 307.0, cov_corr, scale=18.0)
    parts.append(f'  <polygon points="{ell_corr}" fill="#fee2e2" fill-opacity="0.75" stroke="#dc2626" stroke-width="2.2"/>')
    parts.append('  <circle cx="312" cy="307" r="3.5" fill="#dc2626"/>')
    parts.append('  <text x="312" y="368" text-anchor="middle" font-size="12" font-weight="700" fill="#b91c1c">前向自由漂移（需 IMU/足式约束）</text>')
    parts.append('  <text x="232" y="394" text-anchor="middle" font-size="12" fill="#334155">H_tt = Σ nᵢ nᵢᵀ 最小特征值直接衡量几何可观测强度</text>')

    # ================= 右面板：VINS-Mono 视觉重投影残差与 4-DoF 闭环 =================
    parts.append('  <text x="688" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">2. VINS-Mono 针孔重投影残差与 4-DoF 闭环</text>')

    # 用真实三维针孔透视计算相机光心、成像平面四角、路标点 P_W 及投影线
    K_cam = np.array([[220.0, 0.0, 0.0], [0.0, 220.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    # 路标点在相机系真值坐标 P_C_meas 与 预测坐标 P_C_pred
    P_C_true = np.array([1.15, 0.85, 3.2], dtype=float)
    P_C_pred = np.array([0.82, 0.62, 3.2], dtype=float)

    # 在 2D SVG 中投影呈现光心 (524, 226)、像平面在光心右方平行透视框、路标在右上角
    Oc = np.array([524.0, 226.0])
    # 光轴指向右上 (theta_ax = -14 deg)
    ax_dir = np.array([math.cos(math.radians(-14)), math.sin(math.radians(-14))])
    perp_dir = np.array([-ax_dir[1], ax_dir[0]])

    # 成像平面中心距光心 d_img = 115 px, 半高 60 px
    img_c = Oc + 115.0 * ax_dir
    img_top = img_c - 60.0 * perp_dir
    img_bot = img_c + 60.0 * perp_dir

    # 3D 空间路标 P_W 与微偏预测点
    Pw_px = Oc + 310.0 * ax_dir - 56.0 * perp_dir
    # 精确求解射线与成像平面交点 (保证几何光线严格共线穿心!)
    # 像平面法向 ax_dir，方程 (X - img_c) . ax_dir = 0
    t_pred = 115.0 / float(np.dot(Pw_px - Oc, ax_dir))
    z_hat = Oc + t_pred * (Pw_px - Oc)

    # 实测像素 z_pixel (位于像平面上偏下 36px，清晰展现投影残差)
    z_meas = z_hat + 36.0 * perp_dir

    # 绘制光心与光轴
    ax_end = Oc + 350.0 * ax_dir
    parts.append(f'  <line x1="{Oc[0]:.1f}" y1="{Oc[1]:.1f}" x2="{ax_end[0]:.1f}" y2="{ax_end[1]:.1f}" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="5,4"/>')
    parts.append('  <text x="880" y="156" text-anchor="end" font-size="12" fill="#64748b">光轴 Zc</text>')

    # 绘制相机光心锥体边线与像平面
    parts.append(f'  <line x1="{Oc[0]:.1f}" y1="{Oc[1]:.1f}" x2="{img_top[0]:.1f}" y2="{img_top[1]:.1f}" stroke="#64748b" stroke-width="1.6"/>')
    parts.append(f'  <line x1="{Oc[0]:.1f}" y1="{Oc[1]:.1f}" x2="{img_bot[0]:.1f}" y2="{img_bot[1]:.1f}" stroke="#64748b" stroke-width="1.6"/>')
    parts.append(f'  <line x1="{img_top[0]:.1f}" y1="{img_top[1]:.1f}" x2="{img_bot[0]:.1f}" y2="{img_bot[1]:.1f}" stroke="#2563eb" stroke-width="3.0"/>')
    parts.append(f'  <text x="{img_bot[0] + 10:.1f}" y="{img_bot[1] + 8:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#2563eb">成像平面</text>')

    # 光心点
    parts.append(f'  <circle cx="{Oc[0]:.1f}" cy="{Oc[1]:.1f}" r="5.5" fill="#1e293b" stroke="#ffffff" stroke-width="1.5"/>')
    parts.append(f'  <text x="{Oc[0]:.1f}" y="{Oc[1] + 22:.1f}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">光心 Oc (T_CW)</text>')

    # 3D 路标连线与点 P_W
    parts.append(f'  <line x1="{Oc[0]:.1f}" y1="{Oc[1]:.1f}" x2="{Pw_px[0]:.1f}" y2="{Pw_px[1]:.1f}" stroke="#6d28d9" stroke-width="2.2" stroke-dasharray="5,3"/>')
    parts.append(f'  <circle cx="{Pw_px[0]:.1f}" cy="{Pw_px[1]:.1f}" r="5.8" fill="#6d28d9" stroke="#ffffff" stroke-width="1.4"/>')
    parts.append(f'  <text x="{Pw_px[0] - 8:.1f}" y="{Pw_px[1] - 12:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#6d28d9">三维路标 P_W</text>')

    # 预测像素 z_hat = pi(T_CW P_W) 与实测像素 z_pixel 及残差向量 r_visual
    parts.append(f'  <circle cx="{z_hat[0]:.1f}" cy="{z_hat[1]:.1f}" r="4.8" fill="#0d9488" stroke="#ffffff" stroke-width="1.3"/>')
    parts.append(f'  <text x="{z_hat[0] - 12:.1f}" y="{z_hat[1] - 10:.1f}" text-anchor="end" font-size="12" font-weight="700" fill="#0f766e">π(T_CW P_W)</text>')

    parts.append(f'  <circle cx="{z_meas[0]:.1f}" cy="{z_meas[1]:.1f}" r="4.8" fill="#d97706" stroke="#ffffff" stroke-width="1.3"/>')
    parts.append(f'  <text x="{z_meas[0] + 12:.1f}" y="{z_meas[1] + 6:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#b45309">观测像素 z_pixel</text>')

    parts.append(f'  <line x1="{z_hat[0]:.1f}" y1="{z_hat[1]:.1f}" x2="{z_meas[0]:.1f}" y2="{z_meas[1]:.1f}" stroke="#dc2626" stroke-width="2.8" marker-end="url(#arr-red)"/>')
    r_mid = 0.5 * (z_hat + z_meas)
    parts.append(f'  <text x="{r_mid[0] + 14:.1f}" y="{r_mid[1] - 2:.1f}" text-anchor="start" font-size="12" font-weight="700" fill="#dc2626">r_visual</text>')

    # 右面板底部机制卡片
    parts.append('  <rect x="478" y="294" width="424" height="86" rx="8" fill="#ffffff" stroke="#ddd6fe" stroke-width="1.5"/>')
    parts.append('  <text x="492" y="316" font-size="12.5" font-weight="700" fill="#4c1d95">VINS-Mono 紧耦合残差与全局自由度约定：</text>')
    parts.append('  <text x="492" y="339" font-size="12" fill="#1e293b">• 重投影：r_visual = z_pixel - π(T_CW P_W)，T_CW = (T_WB T_BC)⁻¹</text>')
    parts.append('  <text x="492" y="362" font-size="12" font-weight="600" fill="#0f766e">• 4-DoF 闭环：IMU 锁定 Roll/Pitch，回环仅修 (x, y, z, ψ)</text>')
    parts.append('  <text x="688" y="396" text-anchor="middle" font-size="12" fill="#334155">视觉光流重投影与激光点面距离共享“残差→雅可比→流形更新”主线</text>')

    parts.append('  <text x="460" y="424" text-anchor="middle" font-size="12" fill="#334155">总结：激光前端需防共线/共面几何退化，视觉前端依靠精确外参 T_BC 与重力可观性维持全局 4-DoF 一致闭合</text>')
    parts.append('</svg>')
    return "\n".join(parts)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FIG_DIR / "scan_to_map_degeneracy_and_reprojection.svg"
    svg_text = build_scan_to_map_and_reprojection_svg()
    out_path.write_text(svg_text + "\n", encoding="utf-8")
    ET.parse(out_path)
    print(f"[生成并校验通过] {out_path.relative_to(ROOT_DIR)} ({len(svg_text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
