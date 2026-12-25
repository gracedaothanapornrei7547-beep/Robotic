#!/usr/bin/env python3
"""Upgrade existing rl07_*.svg figures to SKILL.md typography/bounds and generate 6 new Chapter 7 SVGs."""

from __future__ import annotations

import math
import re
from pathlib import Path
import xml.etree.ElementTree as ET

FIG_DIR = Path(__file__).resolve().parents[2] / "docs" / "assets" / "figures"
FONT_STACK = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"

EXISTING_RL07 = [
    "rl07_decimation_pd_timing.svg",
    "rl07_train_vs_deploy_pruning.svg",
    "rl07_five_layer_reward_budget.svg",
    "rl07_exp_reward_kernel_sigma.svg",
    "rl07_curriculum_hysteresis_band.svg",
    "rl07_cts_dual_path_and_grad.svg",
    "rl07_cts_covariate_shift_vs_online.svg",
    "rl07_himloco_swav_sinkhorn.svg",
]

STD_DEFS = """  <defs>
    <marker id="arr-gray" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#64748b"/></marker>
    <marker id="arr-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#2563eb"/></marker>
    <marker id="arr-purple" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#6d28d9"/></marker>
    <marker id="arr-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#0d9488"/></marker>
    <marker id="arr-amber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#d97706"/></marker>
    <marker id="arr-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#dc2626"/></marker>
    <marker id="arr-dark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.2" markerHeight="6.2" orient="auto-start-reverse"><path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#334155"/></marker>
  </defs>"""


def _scale_num_str(val: str, factor: float) -> str:
    return f"{float(val) * factor:.2f}".rstrip("0").rstrip(".")


def _scale_path_d(d: str, sx: float, sy: float) -> str:
    tokens = re.findall(r"[A-Za-z]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", d)
    out: list[str] = []
    cmd = ""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if re.match(r"^[A-Za-z]$", tok):
            cmd = tok
            out.append(tok)
            i += 1
            continue
        c = cmd.upper()
        if c in ("M", "L", "T"):
            out.append(_scale_num_str(tokens[i], sx))
            out.append(_scale_num_str(tokens[i + 1], sy))
            i += 2
        elif c == "H":
            out.append(_scale_num_str(tokens[i], sx))
            i += 1
        elif c == "V":
            out.append(_scale_num_str(tokens[i], sy))
            i += 1
        elif c in ("Q", "S"):
            out.append(_scale_num_str(tokens[i], sx))
            out.append(_scale_num_str(tokens[i + 1], sy))
            out.append(_scale_num_str(tokens[i + 2], sx))
            out.append(_scale_num_str(tokens[i + 3], sy))
            i += 4
        elif c == "C":
            for k in range(0, 6, 2):
                out.append(_scale_num_str(tokens[i + k], sx))
                out.append(_scale_num_str(tokens[i + k + 1], sy))
            i += 6
        elif c == "A":
            out.append(_scale_num_str(tokens[i], sx))
            out.append(_scale_num_str(tokens[i + 1], sy))
            out.append(tokens[i + 2])
            out.append(tokens[i + 3])
            out.append(tokens[i + 4])
            out.append(_scale_num_str(tokens[i + 5], sx))
            out.append(_scale_num_str(tokens[i + 6], sy))
            i += 7
        else:
            out.append(tok)
            i += 1
    return " ".join(out)


def _scale_points(pts: str, sx: float, sy: float) -> str:
    pairs = re.findall(r"([-+]?\d*\.?\d+)[,\s]+([-+]?\d*\.?\d+)", pts)
    return " ".join(f"{_scale_num_str(x, sx)},{_scale_num_str(y, sy)}" for x, y in pairs)


def upgrade_existing_svg(path: Path) -> None:
    """Proportionally upscale 720px-wide rl07 SVGs to 920px wide and enforce font-size >= 12.0px."""
    ET.register_namespace("", "http://www.w3.org/2000/svg")
    tree = ET.parse(path)
    root = tree.getroot()
    vb = root.attrib.get("viewBox", "0 0 720 280").split()
    vb_x, vb_y, vb_w, vb_h = [float(v) for v in vb]
    if vb_w >= 900:
        for el in root.iter():
            tag = el.tag.split("}")[-1]
            if tag == "text" and "font-size" in el.attrib:
                fs = float(re.match(r"([0-9.]+)", el.attrib["font-size"]).group(1))
                if fs < 12.0:
                    el.attrib["font-size"] = "12"
        tree.write(path, encoding="utf-8", xml_declaration=False)
        return

    sx = 920.0 / vb_w
    sy = sx
    new_w = round(vb_w * sx)
    new_h = round(vb_h * sy)
    root.attrib["viewBox"] = f"0 0 {new_w} {new_h}"
    root.attrib["width"] = str(new_w)
    root.attrib["height"] = str(new_h)
    root.attrib["font-family"] = FONT_STACK

    in_defs = set()
    for defs in root.iter():
        if defs.tag.split("}")[-1] == "defs":
            for child in defs.iter():
                in_defs.add(child)

    for el in root.iter():
        if el is root or el in in_defs:
            continue
        tag = el.tag.split("}")[-1]
        for attr in ("x", "x1", "x2", "cx", "width", "rx", "r"):
            if attr in el.attrib:
                el.attrib[attr] = _scale_num_str(el.attrib[attr], sx)
        for attr in ("y", "y1", "y2", "cy", "height", "ry"):
            if attr in el.attrib:
                el.attrib[attr] = _scale_num_str(el.attrib[attr], sy)
        if tag == "path" and "d" in el.attrib:
            el.attrib["d"] = _scale_path_d(el.attrib["d"], sx, sy)
        if tag in ("polyline", "polygon") and "points" in el.attrib:
            el.attrib["points"] = _scale_points(el.attrib["points"], sx, sy)
        if "transform" in el.attrib:
            tr = el.attrib["transform"]
            m = re.match(r"rotate\(\s*([-+]?\d*\.?\d+)[,\s]+([-+]?\d*\.?\d+)[,\s]+([-+]?\d*\.?\d+)\s*\)", tr)
            if m:
                ang, rx, ry = m.groups()
                el.attrib["transform"] = f"rotate({ang} {_scale_num_str(rx, sx)} {_scale_num_str(ry, sy)})"
        if tag == "text":
            fs_raw = el.attrib.get("font-size", "12")
            fs = float(re.match(r"([0-9.]+)", fs_raw).group(1))
            new_fs = max(12.0, round(fs * sx * 0.92, 1))
            el.attrib["font-size"] = f"{new_fs:.1f}".rstrip("0").rstrip(".")
        elif tag == "tspan" and "font-size" in el.attrib:
            fs = float(re.match(r"([0-9.]+)", el.attrib["font-size"]).group(1))
            new_fs = max(10.0, round(fs * sx * 0.92, 1))
            el.attrib["font-size"] = f"{new_fs:.1f}".rstrip("0").rstrip(".")

    tree.write(path, encoding="utf-8", xml_declaration=False)


def build_moe_cts_gating_svg() -> str:
    def bars(x0: float, y_base: float, vals: list[float], color: str, max_h: float = 54.0) -> str:
        bw = 26
        gap = 10
        parts = []
        for idx, v in enumerate(vals):
            h = max(3.0, v * max_h)
            x = x0 + idx * (bw + gap)
            y = y_base - h
            parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw}" height="{h:.1f}" rx="3" fill="{color}"/>')
            parts.append(f'<text x="{x + bw/2:.1f}" y="{y_base + 15:.1f}" text-anchor="middle" font-size="12" fill="#475569">E{idx+1}</text>')
        return "\n  ".join(parts)

    healthy_s = bars(505, 168, [0.76, 0.16, 0.05, 0.03], "#0d9488")
    healthy_b = bars(710, 168, [0.27, 0.24, 0.25, 0.24], "#2563eb")
    collapse_b = bars(505, 322, [0.91, 0.04, 0.03, 0.02], "#dc2626")
    overflat_s = bars(710, 322, [0.26, 0.25, 0.24, 0.25], "#d97706")

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{STD_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="5,5"/>

  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">MoE-CTS 学生多专家前向软融合架构</text>

  <rect x="34" y="54" width="394" height="42" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="231" y="79" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">学生本体历史 H_t（如 10 帧 × 45 维 = 450 维）</text>

  <rect x="34" y="124" width="210" height="54" rx="8" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.5"/>
  <text x="139" y="147" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">共享专家特征主干</text>
  <text x="139" y="167" text-anchor="middle" font-size="12" fill="#6d28d9">非 K 套独立重型 MLP</text>

  <rect x="34" y="204" width="210" height="54" rx="8" fill="#ffffff" stroke="#8b5cf6" stroke-width="1.5"/>
  <text x="139" y="227" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">K 个输出头 → e_1 ... e_K</text>
  <text x="139" y="247" text-anchor="middle" font-size="12" fill="#475569">融合潜特征（非分管四腿）</text>

  <rect x="268" y="124" width="160" height="54" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
  <text x="348" y="147" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">独立门控 Gate</text>
  <text x="348" y="167" text-anchor="middle" font-size="12" fill="#92400e">u = G(H_t) → Softmax</text>

  <rect x="268" y="204" width="160" height="54" rx="8" fill="#ffffff" stroke="#d97706" stroke-width="1.5"/>
  <text x="348" y="227" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">软权重 ω_1 ... ω_K</text>
  <text x="348" y="247" text-anchor="middle" font-size="12" fill="#475569">批次平均 → L_LB 均衡</text>

  <line x1="139" y1="96" x2="139" y2="122" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)"/>
  <line x1="348" y1="96" x2="348" y2="122" stroke="#d97706" stroke-width="1.8" marker-end="url(#arr-amber)"/>
  <line x1="139" y1="178" x2="139" y2="202" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arr-purple)"/>
  <line x1="348" y1="178" x2="348" y2="202" stroke="#d97706" stroke-width="1.8" marker-end="url(#arr-amber)"/>

  <rect x="34" y="286" width="394" height="46" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6"/>
  <text x="231" y="307" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">软加权融合 + L2 归一化：z_S = Norm(Σ ω_k e_k)</text>
  <text x="231" y="325" text-anchor="middle" font-size="12" fill="#0f766e">同状态对齐 sg(z_T) 训练主干、输出头与门控</text>
  <line x1="139" y1="258" x2="139" y2="284" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
  <line x1="348" y1="258" x2="348" y2="284" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>

  <rect x="34" y="352" width="394" height="42" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.8"/>
  <text x="231" y="377" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">唯一共享 Actor π_θ([sg(z_S), o_t]) → 12 维关节目标</text>
  <line x1="231" y1="332" x2="231" y2="350" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>

  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">路由健康状态诊断：单样本尖锐 vs 批次均衡</text>

  <rect x="484" y="54" width="408" height="146" rx="10" fill="#ffffff" stroke="#0d9488" stroke-width="1.5"/>
  <text x="688" y="76" text-anchor="middle" font-size="13" font-weight="700" fill="#0f766e">健康路由：高批次熵 H_batch + 中低单样本熵 H_sample</text>
  <text x="572" y="100" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">单样本 ω（按工况专一）</text>
  <text x="777" y="100" text-anchor="middle" font-size="12" font-weight="700" fill="#1e40af">全批均值 ω̄（均衡利用）</text>
  <line x1="498" y1="168" x2="646" y2="168" stroke="#94a3b8" stroke-width="1.2"/>
  <line x1="703" y1="168" x2="851" y2="168" stroke="#94a3b8" stroke-width="1.2"/>
  {healthy_s}
  {healthy_b}

  <rect x="484" y="218" width="408" height="176" rx="10" fill="#ffffff" stroke="#dc2626" stroke-width="1.5"/>
  <text x="688" y="240" text-anchor="middle" font-size="13" font-weight="700" fill="#991b1b">两类典型失效：专家坍缩 vs 误用 L_B 64× 过度均摊</text>
  <text x="572" y="262" text-anchor="middle" font-size="12" font-weight="700" fill="#dc2626">坍缩：β 过小（H_batch 低）</text>
  <text x="777" y="262" text-anchor="middle" font-size="12" font-weight="700" fill="#d97706">均摊：β 过大（H_sample≈lnK）</text>
  <line x1="498" y1="322" x2="646" y2="322" stroke="#94a3b8" stroke-width="1.2"/>
  <line x1="703" y1="322" x2="851" y2="322" stroke="#94a3b8" stroke-width="1.2"/>
  {collapse_b}
  {overflat_s}
  <text x="688" y="366" text-anchor="middle" font-size="12" font-weight="700" fill="#991b1b">严格恒等式：L_B = K²·L_A + 1（K=8 时梯度差 64 倍）</text>
  <text x="688" y="384" text-anchor="middle" font-size="12" fill="#475569">还需核查专家余弦相似度 &lt; 0.9，防权重均衡但输出雷同的伪分工</text>

  <text x="460" y="424" text-anchor="middle" font-size="12.5" font-weight="700" fill="#334155">结论：L_LB 约束全批平均使用率而非单样本平摊；替换 L_A→L_B 时必须同步将 β 缩小 K² 倍</text>
</svg>"""


def build_dreamwaq_cenet_adaboot_svg() -> str:
    x0, x1 = 525.0, 865.0
    y_top, y_bot = 95.0, 250.0
    pts = []
    for i in range(51):
        cv = 2.5 * i / 50.0
        p = 1.0 - math.tanh(cv)
        px = x0 + (cv / 2.5) * (x1 - x0)
        py = y_bot - p * (y_bot - y_top)
        pts.append(f"{px:.1f},{py:.1f}")
    poly = " ".join(pts)

    p01_x = x0 + (0.1 / 2.5) * (x1 - x0)
    p01_y = y_bot - (1.0 - math.tanh(0.1)) * (y_bot - y_top)
    p10_x = x0 + (1.0 / 2.5) * (x1 - x0)
    p10_y = y_bot - (1.0 - math.tanh(1.0)) * (y_bot - y_top)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{STD_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="5,5"/>

  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">CENet VAE 重参数化与论文/社区梯度边界</text>

  <rect x="28" y="54" width="406" height="42" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="231" y="79" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">本体历史 H_t → 共享编码主干 f_t = E_ψ(H_t)</text>

  <rect x="28" y="122" width="180" height="58" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>
  <text x="118" y="145" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">显式速度头 vel_head</text>
  <text x="118" y="167" text-anchor="middle" font-size="12" fill="#0f766e">v̂_t ← L_est = MSE(v̂_t, v_t)</text>

  <rect x="232" y="122" width="202" height="58" rx="8" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.5"/>
  <text x="333" y="145" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">潜分布头 (μ_t, log σ_t²)</text>
  <text x="333" y="167" text-anchor="middle" font-size="12" fill="#6d28d9">z_t = μ_t + σ_t ⊙ ε_t（+ βL_KL）</text>

  <line x1="118" y1="96" x2="118" y2="120" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
  <line x1="333" y1="96" x2="333" y2="120" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arr-purple)"/>

  <rect x="28" y="212" width="406" height="84" rx="10" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
  <text x="231" y="236" text-anchor="middle" font-size="13" font-weight="700" fill="#92400e">重建 Decoder（仅训练期，部署裁剪）</text>
  <text x="231" y="260" text-anchor="middle" font-size="12" fill="#78350f">原论文图 2：Decoder([v̂_t, z_t]) → o_(t+1)（L_rec 可直达速度头）</text>
  <text x="231" y="282" text-anchor="middle" font-size="12" fill="#991b1b">社区代码：Decoder(z_t) → o_t（L_rec 不直接经过独立速度头）</text>

  <line x1="333" y1="180" x2="333" y2="210" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arr-purple)"/>
  <line x1="118" y1="180" x2="118" y2="210" stroke="#d97706" stroke-width="1.6" stroke-dasharray="5,4" marker-end="url(#arr-amber)"/>

  <rect x="28" y="320" width="406" height="72" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.6"/>
  <text x="231" y="344" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">策略推理：Actor([o_t, ṽ_t, z_t]) → 关节动作 a_t</text>
  <text x="231" y="366" text-anchor="middle" font-size="12" fill="#475569">社区版在 Actor 入口对 v̂_t, z_t 执行 detach()，仅断 PPO 支路</text>
  <text x="231" y="384" text-anchor="middle" font-size="12" fill="#0f766e">重参数化噪声 ε_t 在反传时视为常数：∂L/∂μ = g_z，∂L/∂σ = g_z⊙ε</text>

  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">AdaBoot 概率方向：p_boot 是用“估计速度”的概率</text>
  <text x="690" y="58" text-anchor="middle" font-size="12" fill="#475569">p_boot = 1 − tanh(CV(R))，ṽ_t = b·v̂_t + (1−b)·v_t</text>

  <rect x="484" y="74" width="408" height="214" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  <line x1="{x0:.0f}" y1="{y_bot:.0f}" x2="{x1+8:.0f}" y2="{y_bot:.0f}" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-dark)"/>
  <line x1="{x0:.0f}" y1="{y_bot:.0f}" x2="{x0:.0f}" y2="{y_top-10:.0f}" stroke="#334155" stroke-width="1.6" marker-end="url(#arr-dark)"/>

  <line x1="{x0:.0f}" y1="{y_top:.0f}" x2="{x1:.0f}" y2="{y_top:.0f}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4,4"/>
  <line x1="{x0:.0f}" y1="{(y_top+y_bot)/2:.1f}" x2="{x1:.0f}" y2="{(y_top+y_bot)/2:.1f}" stroke="#e2e8f0" stroke-width="1" stroke-dasharray="4,4"/>

  <text x="{x0-8:.0f}" y="{y_top+4:.0f}" text-anchor="end" font-size="12" fill="#475569">1.0</text>
  <text x="{x0-8:.0f}" y="{(y_top+y_bot)/2+4:.1f}" text-anchor="end" font-size="12" fill="#475569">0.5</text>
  <text x="{x0-8:.0f}" y="{y_bot+4:.0f}" text-anchor="end" font-size="12" fill="#475569">0.0</text>
  <text x="{x0:.0f}" y="{y_bot+20:.0f}" text-anchor="middle" font-size="12" fill="#475569">0</text>
  <text x="{p10_x:.1f}" y="{y_bot+20:.0f}" text-anchor="middle" font-size="12" fill="#475569">1.0</text>
  <text x="{x1:.0f}" y="{y_bot+20:.0f}" text-anchor="middle" font-size="12" fill="#475569">2.5 (CV)</text>

  <polyline points="{poly}" fill="none" stroke="#2563eb" stroke-width="2.6"/>

  <circle cx="{p01_x:.1f}" cy="{p01_y:.1f}" r="5.5" fill="#0d9488" stroke="#ffffff" stroke-width="1.5"/>
  <text x="{p01_x+16:.1f}" y="{p01_y+4:.1f}" font-size="12" font-weight="700" fill="#0f766e">稳定期 CV=0.1 → p=0.90（多用 v̂_t）</text>

  <circle cx="{p10_x:.1f}" cy="{p10_y:.1f}" r="5.5" fill="#d97706" stroke="#ffffff" stroke-width="1.5"/>
  <text x="{p10_x+14:.1f}" y="{p10_y-8:.1f}" font-size="12" font-weight="700" fill="#92400e">早期 CV=1.0 → p=0.24（多用真值 v_t）</text>

  <rect x="484" y="302" width="408" height="90" rx="10" fill="#fee2e2" stroke="#dc2626" stroke-width="1.4"/>
  <text x="688" y="325" text-anchor="middle" font-size="12.5" font-weight="700" fill="#991b1b">工程数值安全与反直觉防误区</text>
  <text x="688" y="347" text-anchor="middle" font-size="12" fill="#7f1d1d">1. 回报均值 μ(R) ≤ 0 时须加分母保护 max(|μ(R)|, ε_R)</text>
  <text x="688" y="367" text-anchor="middle" font-size="12" fill="#7f1d1d">2. 严防“全员原地站死导致 CV 极小 → p_boot 假飙升”</text>
  <text x="688" y="385" text-anchor="middle" font-size="12" fill="#7f1d1d">3. 部署无真值 v_t，须核查导出推理是否用 z = μ_t</text>

  <text x="460" y="424" text-anchor="middle" font-size="12.5" font-weight="700" fill="#334155">结论：相同速度下仍需 z_t 区分接触工况；AdaBoot 随收敛把策略从真值平滑过渡到估计速度</text>
</svg>"""


def build_dreamwaq_pp_multimodal_svg() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{STD_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="460" y="32" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">DreamWaQ++ 多模态前向融合、HEM 时空对齐与四大辅助监督目标</text>

  <rect x="24" y="54" width="156" height="58" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>
  <text x="102" y="77" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">本体历史 H_t</text>
  <text x="102" y="98" text-anchor="middle" font-size="12" fill="#0f766e">IMU / 关节（200 Hz）</text>

  <rect x="212" y="54" width="170" height="58" rx="8" fill="#ffffff" stroke="#0d9488" stroke-width="1.5"/>
  <text x="297" y="77" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">本体编码分支</text>
  <text x="297" y="98" text-anchor="middle" font-size="12" fill="#334155">直出 v̂_t 与本体特征 z_t^p</text>

  <line x1="180" y1="83" x2="210" y2="83" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>

  <rect x="24" y="144" width="156" height="62" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="102" y="168" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">历史点云序列</text>
  <text x="102" y="190" text-anchor="middle" font-size="12" fill="#1e40af">深度相机（10 Hz）</text>

  <rect x="212" y="144" width="170" height="62" rx="8" fill="#dbeafe" stroke="#2563eb" stroke-width="1.5"/>
  <text x="297" y="168" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">HEM：SE(3) 对齐记忆</text>
  <text x="297" y="190" text-anchor="middle" font-size="12" fill="#1e3a8a">T_(t←t-k) 旋转+平移拼接</text>

  <rect x="414" y="144" width="174" height="62" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="501" y="168" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">PointNet 置信滤波</text>
  <text x="501" y="190" text-anchor="middle" font-size="12" fill="#334155">1−tanh(σ(P)) → z_t^e</text>

  <line x1="180" y1="175" x2="210" y2="175" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)"/>
  <line x1="382" y1="175" x2="412" y2="175" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)"/>

  <rect x="622" y="74" width="128" height="114" rx="10" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.8"/>
  <text x="686" y="108" text-anchor="middle" font-size="13" font-weight="700" fill="#4c1d95">时空 Mixer</text>
  <text x="686" y="132" text-anchor="middle" font-size="12" fill="#6d28d9">融合 z_t^p + z_t^e</text>
  <text x="686" y="156" text-anchor="middle" font-size="12" font-weight="700" fill="#4c1d95">→ z_t^(pe)</text>
  <text x="686" y="176" text-anchor="middle" font-size="12" fill="#6d28d9">50 Hz 策略节拍</text>

  <path d="M 382 88 L 602 88 L 602 108 L 620 108" fill="none" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
  <path d="M 588 175 L 605 175 L 605 152 L 620 152" fill="none" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)"/>

  <rect x="776" y="74" width="120" height="114" rx="10" fill="#ffffff" stroke="#334155" stroke-width="2"/>
  <text x="836" y="110" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">Actor π_θ</text>
  <text x="836" y="134" text-anchor="middle" font-size="12" fill="#334155">[o_t, v̂_t, z_t^(pe)]</text>
  <text x="836" y="158" text-anchor="middle" font-size="12" fill="#475569">→ 关节动作 a_t</text>
  <text x="836" y="178" text-anchor="middle" font-size="12" fill="#0f766e">上线部署保留</text>
  <line x1="750" y1="131" x2="774" y2="131" stroke="#334155" stroke-width="1.8" marker-end="url(#arr-dark)"/>

  <rect x="24" y="232" width="872" height="164" rx="10" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="460" y="256" text-anchor="middle" font-size="13.5" font-weight="700" fill="#92400e">训练期四大辅助监督目标（高度真值 h_t 与解码器仅用于训练，部署裁剪）</text>

  <rect x="40" y="272" width="198" height="108" rx="8" fill="#ffffff" stroke="#0d9488" stroke-width="1.4"/>
  <text x="139" y="295" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">① 本体 VAE (L_VAE^p)</text>
  <text x="139" y="318" text-anchor="middle" font-size="12" fill="#334155">z_t^p 重建下一帧 o_(t+1)^p</text>
  <text x="139" y="340" text-anchor="middle" font-size="12" fill="#334155">叠加显式速度 MSE(v̂_t, v_t)</text>
  <text x="139" y="364" text-anchor="middle" font-size="12" fill="#0f766e">不经过外感知与 Mixer</text>

  <rect x="254" y="272" width="198" height="108" rx="8" fill="#ffffff" stroke="#6d28d9" stroke-width="1.4"/>
  <text x="353" y="295" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">② 高度 VAE (L_VAE^e)</text>
  <text x="353" y="318" text-anchor="middle" font-size="12" fill="#334155">z_t^(pe) 重建局部高度 h_t</text>
  <text x="353" y="340" text-anchor="middle" font-size="12" fill="#334155">KL 正则对象是融合 z_t^(pe)</text>
  <text x="353" y="364" text-anchor="middle" font-size="12" fill="#6d28d9">误差高时压小自适应 β</text>

  <rect x="468" y="272" width="198" height="108" rx="8" fill="#ffffff" stroke="#dc2626" stroke-width="1.4"/>
  <text x="567" y="295" text-anchor="middle" font-size="12.5" font-weight="700" fill="#991b1b">③ 特权高度对比 L_con</text>
  <text x="567" y="318" text-anchor="middle" font-size="12" fill="#334155">正锚：sg(g_h(h_t)) 停止梯度</text>
  <text x="567" y="340" text-anchor="middle" font-size="12" fill="#334155">负锚：均匀随机潜变量</text>
  <text x="567" y="364" text-anchor="middle" font-size="12" fill="#991b1b">非 z_p 对 z_e 的 InfoNCE</text>

  <rect x="682" y="272" width="198" height="108" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.4"/>
  <text x="781" y="295" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">④ 技能互信息 G_vers</text>
  <text x="781" y="318" text-anchor="middle" font-size="12" fill="#334155">最大化 I(o_t^(pe); z_t^(pe))</text>
  <text x="781" y="340" text-anchor="middle" font-size="12" fill="#334155">防不同地形挤坍成同一点</text>
  <text x="781" y="364" text-anchor="middle" font-size="12" fill="#1e40af">实机须防外参松动 Δz≈LΔθ</text>

  <text x="460" y="424" text-anchor="middle" font-size="12.5" font-weight="700" fill="#334155">结论：点云前瞻几何与本体接触互补；HEM 仅对齐历史静态点云，无法凭空检测视野盲区内的新增动态障碍</text>
</svg>"""


def build_amp_discriminator_loop_svg() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{STD_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="5,5"/>

  <text x="232" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">链路 A：判别器训练（L_D 仅更新 D_ψ）</text>

  <rect x="30" y="56" width="184" height="58" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>
  <text x="122" y="80" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">参考运动库 M</text>
  <text x="122" y="100" text-anchor="middle" font-size="12" fill="#0f766e">相邻转移 ξ^M（无力矩标签）</text>

  <rect x="242" y="56" width="192" height="58" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="338" y="80" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">策略采集 + Replay Buffer</text>
  <text x="338" y="100" text-anchor="middle" font-size="12" fill="#1e40af">相邻转移 ξ^π = (Φ_t, Φ_(t+1))</text>

  <rect x="86" y="148" width="292" height="58" rx="10" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.8"/>
  <text x="232" y="172" text-anchor="middle" font-size="13" font-weight="700" fill="#4c1d95">LSGAN 风格判别器 D_ψ</text>
  <text x="232" y="194" text-anchor="middle" font-size="12" fill="#6d28d9">参考目标 +1，策略目标 −1（非概率）</text>

  <line x1="122" y1="114" x2="176" y2="146" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>
  <line x1="338" y1="114" x2="288" y2="146" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)"/>

  <rect x="30" y="238" width="404" height="72" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.5"/>
  <text x="232" y="262" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">判别总损失：L_D = E[(D−1)²] + E[(D+1)²] + L_GP</text>
  <text x="232" y="284" text-anchor="middle" font-size="12" fill="#78350f">R_1 零中心梯度惩罚稳住真实流形局部平滑度</text>
  <text x="232" y="302" text-anchor="middle" font-size="12" fill="#92400e">仅调用判别器优化器更新参数 ψ</text>
  <line x1="232" y1="206" x2="232" y2="236" stroke="#d97706" stroke-width="1.8" marker-end="url(#arr-amber)"/>

  <rect x="30" y="330" width="404" height="62" rx="8" fill="#fee2e2" stroke="#dc2626" stroke-width="1.6"/>
  <text x="232" y="355" text-anchor="middle" font-size="13" font-weight="700" fill="#991b1b">物理仿真不可微：L_D 绝不直接反传 Actor</text>
  <text x="232" y="378" text-anchor="middle" font-size="12" fill="#7f1d1d">区别于图像 GAN；部署时 D_ψ 与参考库 M 全部剥离</text>

  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">链路 B：风格奖励汇入 PPO（间接塑造 Actor）</text>

  <rect x="486" y="56" width="192" height="58" rx="8" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="1.5"/>
  <text x="582" y="79" text-anchor="middle" font-size="12.5" font-weight="700" fill="#4c1d95">冻结判别器打分 d_t</text>
  <text x="582" y="100" text-anchor="middle" font-size="12" fill="#6d28d9">r_t^S = max(0, 1−¼(d_t−1)²)</text>

  <rect x="704" y="56" width="188" height="58" rx="8" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.5"/>
  <text x="798" y="79" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">手工任务与安全奖励</text>
  <text x="798" y="100" text-anchor="middle" font-size="12" fill="#0f766e">r_t^G（速度/稳定/限幅）</text>

  <rect x="520" y="146" width="340" height="54" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.6"/>
  <text x="690" y="170" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">加权合成总奖励：r_t = w_G r_t^G + w_S r_t^S</text>
  <text x="690" y="190" text-anchor="middle" font-size="12" fill="#475569">r_t^S ∈ [0, 1] 恒非负：低风格分 ≠ 负惩罚或负优势</text>

  <line x1="582" y1="114" x2="626" y2="144" stroke="#6d28d9" stroke-width="1.8" marker-end="url(#arr-purple)"/>
  <line x1="798" y1="114" x2="754" y2="144" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>

  <rect x="520" y="232" width="340" height="54" rx="8" fill="#eff6ff" stroke="#2563eb" stroke-width="1.5"/>
  <text x="690" y="255" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e40af">Rollout 锁定 r_t → Critic 估值 → GAE 优势 Â_t</text>
  <text x="690" y="275" text-anchor="middle" font-size="12" fill="#1e3a8a">同批 PPO 内奖励保持一致，避免中途重算漂移</text>
  <line x1="690" y1="200" x2="690" y2="230" stroke="#2563eb" stroke-width="1.8" marker-end="url(#arr-blue)"/>

  <rect x="520" y="318" width="340" height="74" rx="10" fill="#ffffff" stroke="#0d9488" stroke-width="1.8"/>
  <text x="690" y="344" text-anchor="middle" font-size="13" font-weight="700" fill="#0f766e">PPO-Clip 更新 Actor θ 与 Critic φ</text>
  <text x="690" y="366" text-anchor="middle" font-size="12" fill="#334155">不取代 MoE-CTS/HIM 表征模块，仍服从入口 detach</text>
  <text x="690" y="384" text-anchor="middle" font-size="12" fill="#475569">允许步态随推挤与速度自由调相（优于显式轨迹跟踪）</text>
  <line x1="690" y1="286" x2="690" y2="316" stroke="#0d9488" stroke-width="1.8" marker-end="url(#arr-teal)"/>

  <text x="460" y="424" text-anchor="middle" font-size="12.5" font-weight="700" fill="#334155">结论：AMP 用判别器替代繁琐步态手工塑形，但核心任务指标与硬件安全限幅必须保留</text>
</svg>"""


def build_stop_grad_map_svg() -> str:
    steps = [
        ("1. 锁定单一 Loss", "明确当前审计哪一条标量损失", "#eff6ff", "#2563eb", "#1e40af"),
        ("2. 核对直接预测值", "查清该 Loss 依赖哪些前向输出头", "#f0fdfa", "#0d9488", "#0f766e"),
        ("3. 回溯可微模块", "沿计算图追踪上游网络拓扑路径", "#f5f3ff", "#8b5cf6", "#4c1d95"),
        ("4. 检查 detach / no_grad", "截断支路梯度为零，但不冻结他路", "#fee2e2", "#dc2626", "#991b1b"),
        ("5. backward() 算梯度", "仅计算并累加 .grad，尚未改权", "#fef3c7", "#d97706", "#92400e"),
        ("6. Optimizer.step()", "参数在管辖列表内才真正改写权重", "#ffffff", "#334155", "#0f172a"),
    ]
    left_blocks = []
    for i, (title, sub, fill, stroke, fg) in enumerate(steps):
        y = 54 + i * 58
        left_blocks.append(f'<rect x="34" y="{y}" width="392" height="44" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
        left_blocks.append(f'<text x="50" y="{y+19}" font-size="12.5" font-weight="700" fill="{fg}">{title}</text>')
        left_blocks.append(f'<text x="50" y="{y+36}" font-size="12" fill="#334155">{sub}</text>')
        if i < len(steps) - 1:
            left_blocks.append(f'<line x1="230" y1="{y+44}" x2="230" y2="{y+56}" stroke="#64748b" stroke-width="1.6" marker-end="url(#arr-gray)"/>')

    cols = ["Teacher", "Actor", "Critic", "Experts", "Gate"]
    rows = [
        ("教师 PPO", [1, 1, 0, 0, 0]),
        ("学生 PPO", [0, 1, 0, 0, 0]),
        ("联合 Value", [0, 0, 1, 0, 0]),
        ("学生 L_latent", [0, 0, 0, 1, 1]),
        ("学生 L_LB", [0, 0, 0, 0, 1]),
    ]
    mat = []
    cx0 = 594
    cw = 58
    for ci, cname in enumerate(cols):
        mat.append(f'<text x="{cx0 + ci*cw + cw/2:.1f}" y="82" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">{cname}</text>')
    for ri, (rname, flags) in enumerate(rows):
        ry = 94 + ri * 32
        mat.append(f'<text x="584" y="{ry+20}" text-anchor="end" font-size="12" font-weight="700" fill="#334155">{rname}</text>')
        for ci, fl in enumerate(flags):
            rx = cx0 + ci * cw + 4
            if fl:
                mat.append(f'<rect x="{rx}" y="{ry+2}" width="{cw-8}" height="24" rx="5" fill="#d1fae5" stroke="#0d9488" stroke-width="1.2"/>')
                mat.append(f'<text x="{rx+(cw-8)/2:.1f}" y="{ry+19}" text-anchor="middle" font-size="12" font-weight="700" fill="#0f766e">更新</text>')
            else:
                mat.append(f'<rect x="{rx}" y="{ry+2}" width="{cw-8}" height="24" rx="5" fill="#f1f5f9" stroke="#cbd5e1" stroke-width="1"/>')
                mat.append(f'<text x="{rx+(cw-8)/2:.1f}" y="{ry+19}" text-anchor="middle" font-size="12" fill="#94a3b8">—</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{STD_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <line x1="460" y1="20" x2="460" y2="404" stroke="#cbd5e1" stroke-width="1.5" stroke-dasharray="5,5"/>

  <text x="230" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">跨框架通用梯度审计六步流水线</text>
  {"".join(left_blocks)}

  <text x="690" y="34" text-anchor="middle" font-size="14.5" font-weight="700" fill="#0f172a">MoE-CTS 五 Loss 参数更新归属矩阵</text>
  <rect x="484" y="54" width="408" height="206" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
  {"".join(mat)}

  <rect x="484" y="274" width="408" height="120" rx="10" fill="#fee2e2" stroke="#dc2626" stroke-width="1.4"/>
  <text x="688" y="297" text-anchor="middle" font-size="13" font-weight="700" fill="#991b1b">四处核心停止梯度边界（局部断链，绝非全局冻结）</text>
  <text x="500" y="320" font-size="12" fill="#7f1d1d">① Rollout 采样 no_grad()：仅省显存，训练阶段重前向建图</text>
  <text x="500" y="341" font-size="12" fill="#7f1d1d">② 学生 z_S 进 Actor 前 detach()：学生轨迹仍更新共享 Actor</text>
  <text x="500" y="362" font-size="12" fill="#7f1d1d">③ 蒸馏目标 sg(z_T)：锁靶心防塌缩，教师仍靠教师 PPO 学习</text>
  <text x="500" y="383" font-size="12" fill="#7f1d1d">④ 潜特征进 Critic 前 detach()：防价值回归扰动表征空间</text>

  <text x="460" y="424" text-anchor="middle" font-size="12.5" font-weight="700" fill="#334155">结论：区分动作限幅 Clip、PPO 收益封顶 Clip 与梯度范数 Clip；审图必查 detach 与 Optimizer 归属</text>
</svg>"""


def build_seven_frameworks_roadmap_svg() -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 440" width="920" height="440" font-family="{FONT_STACK}">
{STD_DEFS}
  <rect x="4" y="4" width="912" height="432" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="460" y="32" text-anchor="middle" font-size="15" font-weight="700" fill="#0f172a">七大足式 RL 框架全景分工图：优化底座 × 信息表征 × 奖励风格</text>

  <rect x="24" y="54" width="212" height="338" rx="10" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.6"/>
  <text x="130" y="80" text-anchor="middle" font-size="13.5" font-weight="700" fill="#4c1d95">第一层：策略优化底座</text>
  <rect x="40" y="100" width="180" height="122" rx="8" fill="#ffffff" stroke="#8b5cf6" stroke-width="1.5"/>
  <text x="130" y="126" text-anchor="middle" font-size="13" font-weight="700" fill="#4c1d95">PPO-Clip + GAE</text>
  <text x="130" y="150" text-anchor="middle" font-size="12" fill="#334155">解决：如何用交互数据</text>
  <text x="130" y="170" text-anchor="middle" font-size="12" fill="#334155">稳健更新连续控制策略</text>
  <text x="130" y="194" text-anchor="middle" font-size="12" fill="#6d28d9">不限定单帧/多帧输入</text>
  <text x="130" y="212" text-anchor="middle" font-size="12" fill="#6d28d9">绕开不可微物理仿真</text>

  <rect x="40" y="242" width="180" height="132" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
  <text x="130" y="266" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">底层物理与部署接口</text>
  <text x="130" y="290" text-anchor="middle" font-size="12" fill="#334155">50 Hz 策略 → 200 Hz PD</text>
  <text x="130" y="312" text-anchor="middle" font-size="12" fill="#334155">六重 Sim-to-Real 对齐</text>
  <text x="130" y="334" text-anchor="middle" font-size="12" fill="#334155">观测归一化 / 关节方向</text>
  <text x="130" y="356" text-anchor="middle" font-size="12" fill="#0f766e">默认角 / 缩放 / 限幅</text>

  <rect x="262" y="54" width="396" height="338" rx="10" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.6"/>
  <text x="460" y="80" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f766e">第二层：受限传感下的信息表征（同层选型）</text>

  <rect x="278" y="96" width="364" height="50" rx="8" fill="#ffffff" stroke="#0d9488" stroke-width="1.4"/>
  <text x="292" y="117" font-size="12.5" font-weight="700" fill="#0f766e">HiMLoco</text>
  <text x="372" y="117" font-size="12" fill="#334155">步后速度 MSE + SwAV 双向原型（无教师路径）</text>
  <text x="292" y="137" font-size="12" fill="#475569">部署留：Source Encoder + Actor（极低延迟 &lt;0.2 ms）</text>

  <rect x="278" y="154" width="364" height="50" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.4"/>
  <text x="292" y="175" font-size="12.5" font-weight="700" fill="#1e40af">CTS</text>
  <text x="372" y="175" font-size="12" fill="#334155">并发特权教师 + 同状态学生对齐（降漂移至 O(εT)）</text>
  <text x="292" y="195" font-size="12" fill="#475569">部署留：Student Encoder + 共享 Actor（剥离 Teacher）</text>

  <rect x="278" y="212" width="364" height="50" rx="8" fill="#ffffff" stroke="#2563eb" stroke-width="1.4"/>
  <text x="292" y="233" font-size="12.5" font-weight="700" fill="#1e40af">MoE-CTS</text>
  <text x="372" y="233" font-size="12" fill="#334155">CTS 升级多专家软融合 + 批次均衡 L_A（防 64× 误用）</text>
  <text x="292" y="253" font-size="12" fill="#475569">部署留：StudentMoEEncoder + 共享 Actor</text>

  <rect x="278" y="270" width="364" height="50" rx="8" fill="#ffffff" stroke="#6d28d9" stroke-width="1.4"/>
  <text x="292" y="291" font-size="12.5" font-weight="700" fill="#4c1d95">DreamWaQ</text>
  <text x="372" y="291" font-size="12" fill="#334155">CENet 速度 + VAE 重建 + AdaBoot 平滑过渡</text>
  <text x="292" y="311" font-size="12" fill="#475569">部署留：CENet 编码分支 + Actor（剥离 Decoder）</text>

  <rect x="278" y="328" width="364" height="50" rx="8" fill="#ffffff" stroke="#d97706" stroke-width="1.4"/>
  <text x="292" y="349" font-size="12.5" font-weight="700" fill="#92400e">DreamWaQ++</text>
  <text x="378" y="349" font-size="12" fill="#334155">叠加 10 Hz 点云 + HEM SE(3) + 高度正锚对比</text>
  <text x="292" y="369" font-size="12" fill="#475569">部署留：HEM + 多模态 Mixer + Actor（前瞻几何）</text>

  <rect x="684" y="54" width="212" height="338" rx="10" fill="#fffbeb" stroke="#d97706" stroke-width="1.6"/>
  <text x="790" y="80" text-anchor="middle" font-size="13.5" font-weight="700" fill="#92400e">第三层：行为目标与风格</text>

  <rect x="700" y="100" width="180" height="122" rx="8" fill="#ffffff" stroke="#d97706" stroke-width="1.5"/>
  <text x="790" y="126" text-anchor="middle" font-size="13" font-weight="700" fill="#92400e">五层手工奖励 + 课程</text>
  <text x="790" y="150" text-anchor="middle" font-size="12" fill="#334155">任务 / 稳定 / 动作质量</text>
  <text x="790" y="170" text-anchor="middle" font-size="12" fill="#334155">步态接触 / 终止安全</text>
  <text x="790" y="194" text-anchor="middle" font-size="12" fill="#92400e">滞回带课程防振荡</text>
  <text x="790" y="212" text-anchor="middle" font-size="12" fill="#92400e">排查 Scale 与 Hacking</text>

  <rect x="700" y="242" width="180" height="132" rx="8" fill="#ffffff" stroke="#dc2626" stroke-width="1.5"/>
  <text x="790" y="266" text-anchor="middle" font-size="13" font-weight="700" fill="#991b1b">AMP 对抗运动先验</text>
  <text x="790" y="290" text-anchor="middle" font-size="12" fill="#334155">LSGAN 判别器提取</text>
  <text x="790" y="310" text-anchor="middle" font-size="12" fill="#334155">非负风格奖励 r_t^S</text>
  <text x="790" y="334" text-anchor="middle" font-size="12" fill="#991b1b">可叠加在表征框架之上</text>
  <text x="790" y="356" text-anchor="middle" font-size="12" fill="#475569">但需权衡风格与越障冲突</text>

  <line x1="236" y1="220" x2="260" y2="220" stroke="#64748b" stroke-width="2" marker-end="url(#arr-gray)"/>
  <line x1="682" y1="220" x2="660" y2="220" stroke="#64748b" stroke-width="2" marker-end="url(#arr-gray)"/>

  <text x="460" y="424" text-anchor="middle" font-size="12.5" font-weight="700" fill="#334155">结论：七大框架分工协作而非单向覆盖；表征与风格可跨层组合，但始终受限于物理可观测性下界</text>
</svg>"""


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for name in EXISTING_RL07:
        p = FIG_DIR / name
        if p.exists():
            upgrade_existing_svg(p)
            print(f"[UPGRADED] {name}")

    new_figs = {
        "rl07_moe_cts_gating_balance.svg": build_moe_cts_gating_svg(),
        "rl07_dreamwaq_cenet_adaboot.svg": build_dreamwaq_cenet_adaboot_svg(),
        "rl07_dreamwaq_pp_multimodal.svg": build_dreamwaq_pp_multimodal_svg(),
        "rl07_amp_discriminator_loop.svg": build_amp_discriminator_loop_svg(),
        "rl07_stop_grad_map.svg": build_stop_grad_map_svg(),
        "rl07_seven_frameworks_roadmap.svg": build_seven_frameworks_roadmap_svg(),
    }
    for name, content in new_figs.items():
        (FIG_DIR / name).write_text(content, encoding="utf-8")
        print(f"[CREATED]  {name}")


if __name__ == "__main__":
    main()
