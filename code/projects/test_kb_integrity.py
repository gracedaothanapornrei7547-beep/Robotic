"""Automated Gate 1 / Gate 2 black-box acceptance & regression suite for robotics KB.

Covers:
1. All active SVGs under docs/assets/figures/*.svg (audit_kb_doc + regression checks
   for user-reported SVGs and Chapter 1–9 repaired structural/geometric invariants).
2. All active Markdown files under docs/ (consecutive 图 N captions, 100% body-text
   citation, same-section placement without cross-section/delayed misplacement).
3. Chapter 9 technical, symbolic, numerical, and placement regressions.
4. Built-HTML Gate 2 verification (MathJax display & inline width <= 72ex and internal
   #fragment anchor resolution) enabled via KB_CHECK_DIST=1 or `--dist`.
"""

from __future__ import annotations

import argparse
import colorsys
import math
import os
import re
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = REPO_ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "assets" / "figures"
DIST_DIR = DOCS_DIR / ".vitepress" / "dist"
AUDIT_SCRIPTS_DIR = REPO_ROOT / ".agents" / "skills" / "robotics-docs" / "scripts"

if AUDIT_SCRIPTS_DIR.is_dir() and str(AUDIT_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(AUDIT_SCRIPTS_DIR))

try:
    import audit_kb_doc as akd  # noqa: E402
except ImportError:
    akd = None  # type: ignore[assignment]

SVG_NS = "{http://www.w3.org/2000/svg}"
IMAGE_LINE_RE = re.compile(r"^\s*!\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(([^)]+)\)\s*$")
CAPTION_RE = re.compile(r"^\s*\*图\s*(\d+)\b")
EXT_FIG_REF_RE = re.compile(r"(?:论文|原文|原|文献|参考)\s*图\s*\d+(?:\s*[–—\-~至到]\s*图?\s*\d+)?")
FIG_RANGE_RE = re.compile(r"图\s*(\d+)\s*[–—\-~至到]\s*图?\s*(\d+)")
FIG_SINGLE_RE = re.compile(r"图\s*(\d+)")
H2_RE = re.compile(r"^##\s+(.+)$")
H3_RE = re.compile(r"^###\s+(.+)$")
LINK_RE = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(([^)]+)\)")


def _iter_active_markdown_files() -> list[Path]:
    return sorted(
        p
        for p in DOCS_DIR.rglob("*.md")
        if ".vitepress" not in p.parts and "archive" not in p.parts
    )


def _iter_active_svgs() -> list[Path]:
    return sorted(FIGURES_DIR.rglob("*.svg"))


def _strip_fenced_code(lines: list[str]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if not in_fence:
            m = re.match(r"^(`{3,}|~{3,})", stripped)
            if m:
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
                in_fence = True
                continue
            out.append((lineno, line))
        else:
            if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                in_fence = False
    return out


def _extract_fig_citations(line: str) -> set[int]:
    cleaned = EXT_FIG_REF_RE.sub(" ", line)
    cited: set[int] = set()
    for m in FIG_RANGE_RE.finditer(cleaned):
        a, b = int(m.group(1)), int(m.group(2))
        if 1 <= a <= b <= 50:
            cited.update(range(a, b + 1))
    for m in FIG_SINGLE_RE.finditer(cleaned):
        cited.add(int(m.group(1)))
    return cited


def _parse_md_figures_and_citations(
    path: Path,
) -> tuple[list[dict[str, object]], dict[int, list[dict[str, object]]], list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    clean = _strip_fenced_code(lines)

    h2_idx = 0
    h3_idx: int | None = None
    figures: list[dict[str, object]] = []
    citations: dict[int, list[dict[str, object]]] = {}
    caption_lines: set[int] = set()
    img_count = 0
    errors: list[str] = []

    for pos, (lineno, line) in enumerate(clean):
        if H2_RE.match(line):
            h2_idx += 1
            h3_idx = None
            continue
        if H3_RE.match(line):
            h3_idx = (h3_idx or 0) + 1
            continue

        m_img = IMAGE_LINE_RE.match(line)
        if m_img:
            img_count += 1
            src = m_img.group(1).strip().split()[0]
            cap_num: int | None = None
            nxt_pos = pos + 1
            while nxt_pos < len(clean) and not clean[nxt_pos][1].strip():
                nxt_pos += 1
            if nxt_pos < len(clean):
                cap_lineno, cap_line = clean[nxt_pos]
                m_cap = CAPTION_RE.match(cap_line)
                if m_cap:
                    cap_num = int(m_cap.group(1))
                    caption_lines.add(cap_lineno)
            figures.append(
                {
                    "img_idx": img_count,
                    "cap_num": cap_num,
                    "line": lineno,
                    "src": src,
                    "h2": h2_idx,
                    "h3": h3_idx,
                }
            )
            continue

        if lineno in caption_lines:
            continue

        if CAPTION_RE.match(line):
            errors.append(f"{path}:{lineno}: 孤立图注行未紧跟在插图后 -> {line.strip()[:40]}")
            continue

        for num in _extract_fig_citations(line):
            citations.setdefault(num, []).append(
                {"line": lineno, "h2": h2_idx, "h3": h3_idx}
            )

    return figures, citations, errors


# ---------------------------------------------------------------------------
# SVG geometry helpers
# ---------------------------------------------------------------------------
def _parse_float(raw: str | None, default: float = 0.0) -> float:
    if not raw:
        return default
    m = re.match(r"^\s*(-?\d+(?:\.\d+)?)", raw)
    return float(m.group(1)) if m else default


def _parse_svg_bounds(root: ET.Element) -> tuple[float, float, float, float]:
    vb = root.attrib.get("viewBox")
    if vb:
        parts = [float(p) for p in re.split(r"[\s,]+", vb.strip()) if p]
        if len(parts) == 4:
            return parts[0], parts[1], parts[2], parts[3]
    w = _parse_float(root.attrib.get("width"), 920.0) or 920.0
    h = _parse_float(root.attrib.get("height"), 440.0) or 440.0
    return 0.0, 0.0, w, h


def _parse_path_segments(d: str) -> list[tuple[float, float, float, float]]:
    tokens = re.findall(r"[A-Za-z]|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", d)
    segs: list[tuple[float, float, float, float]] = []
    i = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0

    def next_f() -> float:
        nonlocal i
        val = float(tokens[i])
        i += 1
        return val

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                if math.hypot(cx - sx, cy - sy) > 1e-6:
                    segs.append((cx, cy, sx, sy))
                cx, cy = sx, sy
            continue

        if cmd == "M":
            cx, cy = next_f(), next_f()
            sx, sy = cx, cy
            cmd = "L"
        elif cmd == "m":
            cx, cy = cx + next_f(), cy + next_f()
            sx, sy = cx, cy
            cmd = "l"
        elif cmd == "L":
            nx, ny = next_f(), next_f()
            segs.append((cx, cy, nx, ny))
            cx, cy = nx, ny
        elif cmd == "l":
            nx, ny = cx + next_f(), cy + next_f()
            segs.append((cx, cy, nx, ny))
            cx, cy = nx, ny
        elif cmd == "H":
            nx = next_f()
            segs.append((cx, cy, nx, cy))
            cx = nx
        elif cmd == "h":
            nx = cx + next_f()
            segs.append((cx, cy, nx, cy))
            cx = nx
        elif cmd == "V":
            ny = next_f()
            segs.append((cx, cy, cx, ny))
            cy = ny
        elif cmd == "v":
            ny = cy + next_f()
            segs.append((cx, cy, cx, ny))
            cy = ny
        elif cmd in ("Q", "q"):
            cpx, cpy = next_f(), next_f()
            ex, ey = next_f(), next_f()
            if cmd == "q":
                ex, ey = cx + ex, cy + ey
            segs.append((cx, cy, ex, ey))
            cx, cy = ex, ey
        elif cmd in ("C", "c"):
            _ = next_f(), next_f(), next_f(), next_f()
            ex, ey = next_f(), next_f()
            if cmd == "c":
                ex, ey = cx + ex, cy + ey
            segs.append((cx, cy, ex, ey))
            cx, cy = ex, ey
        else:
            i += 1
    return segs


def _parse_polyline_segments(points: str) -> list[tuple[float, float, float, float]]:
    nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", points)]
    pts = list(zip(nums[0::2], nums[1::2]))
    return [(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]) for i in range(len(pts) - 1)]


def _parse_hex_rgb(color: str) -> tuple[float, float, float] | None:
    c = color.strip().lower()
    named = {
        "black": "#000000",
        "white": "#ffffff",
        "red": "#ff0000",
        "green": "#008000",
        "blue": "#0000ff",
        "orange": "#ffa500",
        "purple": "#800080",
        "gray": "#808080",
        "grey": "#808080",
    }
    c = named.get(c, c)
    if not c.startswith("#"):
        return None
    hx = c[1:]
    if len(hx) == 3:
        hx = "".join(ch * 2 for ch in hx)
    if len(hx) != 6:
        return None
    try:
        return int(hx[0:2], 16) / 255.0, int(hx[2:4], 16) / 255.0, int(hx[4:6], 16) / 255.0
    except ValueError:
        return None


def _colors_compatible(c1: str, c2: str) -> bool:
    s1, s2 = c1.strip().lower(), c2.strip().lower()
    if s1 == s2:
        return True
    rgb1, rgb2 = _parse_hex_rgb(s1), _parse_hex_rgb(s2)
    if rgb1 is None or rgb2 is None:
        return s1 == s2
    h1, _, sat1 = colorsys.rgb_to_hls(*rgb1)
    h2, _, sat2 = colorsys.rgb_to_hls(*rgb2)
    if sat1 < 0.30 and sat2 < 0.30:
        return True
    if (sat1 < 0.30 and sat2 >= 0.35) or (sat2 < 0.30 and sat1 >= 0.35):
        return False
    hue_diff = min(abs(h1 - h2), 1.0 - abs(h1 - h2)) * 360.0
    return hue_diff <= 25.0


def _is_light_grid_stroke(el: ET.Element) -> bool:
    if el.attrib.get("marker-end"):
        return False
    rgb = _parse_hex_rgb(el.attrib.get("stroke", ""))
    if rgb is None:
        return False
    return min(rgb) >= 0.78 and (max(rgb) - min(rgb)) <= 0.12


def _est_crossing_text_span(txt: str, fs: float) -> float:
    w = 0.0
    for ch in txt:
        cp = ord(ch)
        if 0x0300 <= cp <= 0x036F or 0x20D0 <= cp <= 0x20FF:
            continue
        if (0x4E00 <= cp <= 0x9FFF) or (0xFF00 <= cp <= 0xFFEF):
            w += fs * 0.98
        elif ch in ".,:;!|[]()/\\- '":
            w += fs * 0.34
        elif cp > 127:
            w += fs * 0.65
        else:
            w += fs * 0.54
    return w


def _segment_intersects_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    bx0: float,
    by0: float,
    bx1: float,
    by1: float,
) -> bool:
    dx, dy = x2 - x1, y2 - y1
    t0, t1 = 0.0, 1.0
    for p, q in [
        (-dx, x1 - bx0),
        (dx, bx1 - x1),
        (-dy, y1 - by0),
        (dy, by1 - y1),
    ]:
        if abs(p) < 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _text_bbox(el: ET.Element, inherited_fs: float = 12.0) -> tuple[float, float, float, float, str] | None:
    if "rotate" in el.attrib.get("transform", ""):
        return None
    if "x" not in el.attrib or "y" not in el.attrib:
        return None
    tx = _parse_float(el.attrib.get("x"))
    ty = _parse_float(el.attrib.get("y"))
    fs = _parse_float(el.attrib.get("font-size"), inherited_fs)
    txt = "".join(el.itertext()).strip()
    if not txt:
        return None
    anc = el.attrib.get("text-anchor", "start")
    span = _est_crossing_text_span(txt, fs)
    x0 = tx if anc == "start" else (tx - span if anc == "end" else tx - 0.5 * span)
    return x0, ty - 0.85 * fs, x0 + span, ty + 0.25 * fs, txt


def _collect_unbuffered_text_line_crossings(
    svg_path: Path,
    *,
    ignore_axes: bool = False,
) -> list[str]:
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    defs_els = {sub for d in root.findall(f".//{SVG_NS}defs") for sub in d.iter()}
    _, _, vb_w, vb_h = _parse_svg_bounds(root)

    # Record draw order of lines/segments, opaque white pill rects, and texts
    # while inheriting font-size down through <svg> and <g> ancestors.
    events: list[tuple[str, object]] = []

    def walk(el: ET.Element, inherited_fs: float = 12.0) -> None:
        if el in defs_els:
            return
        tag = el.tag.split("}")[-1]
        cur_fs = _parse_float(el.attrib.get("font-size"), inherited_fs)
        if tag == "line":
            if not (ignore_axes and (el.attrib.get("stroke-dasharray") or _is_light_grid_stroke(el))):
                x1 = _parse_float(el.attrib.get("x1"))
                y1 = _parse_float(el.attrib.get("y1"))
                x2 = _parse_float(el.attrib.get("x2"))
                y2 = _parse_float(el.attrib.get("y2"))
                events.append(("seg", (x1, y1, x2, y2, el.attrib.get("stroke", ""))))
        elif tag == "path" and el.attrib.get("fill", "none").lower() == "none":
            if not (ignore_axes and (el.attrib.get("stroke-dasharray") or _is_light_grid_stroke(el))):
                for seg in _parse_path_segments(el.attrib.get("d", "")):
                    events.append(("seg", (*seg, el.attrib.get("stroke", ""))))
        elif tag == "polyline" and el.attrib.get("fill", "none").lower() == "none":
            if not (ignore_axes and (el.attrib.get("stroke-dasharray") or _is_light_grid_stroke(el))):
                for seg in _parse_polyline_segments(el.attrib.get("points", "")):
                    events.append(("seg", (*seg, el.attrib.get("stroke", ""))))
        elif tag == "rect":
            rw = _parse_float(el.attrib.get("width"))
            rh = _parse_float(el.attrib.get("height"))
            if not (rw >= vb_w * 0.9 and rh >= vb_h * 0.9):
                fill = el.attrib.get("fill", "").strip().lower()
                op = _parse_float(el.attrib.get("fill-opacity", el.attrib.get("opacity")), 1.0)
                if fill in ("#fff", "#ffffff", "white") and op >= 0.8:
                    rx = _parse_float(el.attrib.get("x"))
                    ry = _parse_float(el.attrib.get("y"))
                    events.append(("pill", (rx, ry, rx + rw, ry + rh)))
        elif tag == "text":
            bb = _text_bbox(el, cur_fs)
            if bb is not None:
                events.append(("text", bb))
            return

        for child in el:
            walk(child, cur_fs)

    walk(root)

    crossings: list[str] = []
    for t_idx, (kind, payload) in enumerate(events):
        if kind != "text":
            continue
        bx0, by0, bx1, by1, txt = payload  # type: ignore[misc]
        for s_idx, (s_kind, s_payload) in enumerate(events):
            if s_kind != "seg":
                continue
            x1, y1, x2, y2, _ = s_payload  # type: ignore[misc]
            if not _segment_intersects_bbox(x1, y1, x2, y2, bx0, by0, bx1, by1):
                continue
            # Check whether an opaque white pill rect drawn AFTER the segment and BEFORE the text shields it
            shielded = False
            if s_idx < t_idx:
                for p_idx in range(s_idx + 1, t_idx):
                    if events[p_idx][0] == "pill":
                        px0, py0, px1, py1 = events[p_idx][1]  # type: ignore[misc]
                        if px0 <= bx0 + 2 and py0 <= by0 + 2 and px1 >= bx1 - 2 and py1 >= by1 - 2:
                            shielded = True
                            break
            if not shielded:
                crossings.append(
                    f"{svg_path.name}: 文本 '{txt}' 与线段 ({x1:.1f},{y1:.1f})-({x2:.1f},{y2:.1f}) 相交"
                )
    return crossings


def _point_to_rect_edge_dist(px: float, py: float, rx: float, ry: float, rw: float, rh: float) -> float:
    dx = max(rx - px, 0.0, px - (rx + rw))
    dy = max(ry - py, 0.0, py - (ry + rh))
    if dx > 0.0 or dy > 0.0:
        return math.hypot(dx, dy)
    # Inside rect: distance to nearest edge
    return min(px - rx, rx + rw - px, py - ry, ry + rh - py)


def _check_marker_arrows_reach_targets(svg_path: Path, max_gap: float = 3.5) -> list[str]:
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    defs_els = {sub for d in root.findall(f".//{SVG_NS}defs") for sub in d.iter()}
    _, _, vb_w, vb_h = _parse_svg_bounds(root)

    marker_colors: dict[str, str] = {}
    for m in root.findall(f".//{SVG_NS}marker"):
        mid = m.attrib.get("id", "")
        fills = [c.attrib.get("fill", "").lower() for c in m if c.attrib.get("fill")]
        if mid and fills:
            marker_colors[mid] = fills[0]

    rects: list[tuple[float, float, float, float]] = []
    circles: list[tuple[float, float, float]] = []
    for el in root.iter():
        if el in defs_els:
            continue
        tag = el.tag.split("}")[-1]
        if tag == "rect":
            rw = _parse_float(el.attrib.get("width"))
            rh = _parse_float(el.attrib.get("height"))
            if rw >= vb_w * 0.9 and rh >= vb_h * 0.9:
                continue
            rects.append(
                (
                    _parse_float(el.attrib.get("x")),
                    _parse_float(el.attrib.get("y")),
                    rw,
                    rh,
                )
            )
        elif tag == "circle":
            circles.append(
                (
                    _parse_float(el.attrib.get("cx")),
                    _parse_float(el.attrib.get("cy")),
                    _parse_float(el.attrib.get("r")),
                )
            )

    errors: list[str] = []
    for el in root.iter():
        if el in defs_els:
            continue
        m_end = el.attrib.get("marker-end", "")
        if not m_end:
            continue
        m_id = re.search(r"url\(#([^)]+)\)", m_end)
        stroke = el.attrib.get("stroke", "").lower()
        if m_id and m_id.group(1) in marker_colors and stroke:
            m_fill = marker_colors[m_id.group(1)]
            if not _colors_compatible(m_fill, stroke):
                errors.append(
                    f"{svg_path.name}: 箭头 marker #{m_id.group(1)} 颜色 {m_fill} 与线色 {stroke} 不一致"
                )

        tag = el.tag.split("}")[-1]
        if tag == "line":
            ex, ey = _parse_float(el.attrib.get("x2")), _parse_float(el.attrib.get("y2"))
        elif tag == "path":
            segs = _parse_path_segments(el.attrib.get("d", ""))
            if not segs:
                continue
            ex, ey = segs[-1][2], segs[-1][3]
        elif tag == "polyline":
            segs = _parse_polyline_segments(el.attrib.get("points", ""))
            if not segs:
                continue
            ex, ey = segs[-1][2], segs[-1][3]
        else:
            continue

        dists = [_point_to_rect_edge_dist(ex, ey, *r) for r in rects]
        dists.extend(abs(math.hypot(ex - cx, ey - cy) - r) for cx, cy, r in circles)
        if dists and min(dists) > max_gap:
            errors.append(
                f"{svg_path.name}: 箭头终点 ({ex:.1f},{ey:.1f}) 悬空，距最近目标框/节点边界 {min(dists):.1f}px > {max_gap}px"
            )
    return errors


# ---------------------------------------------------------------------------
# 1. Repo-wide SVG structural invariants & specific SVG regressions
# ---------------------------------------------------------------------------
def test_all_svgs_pass_audit_kb_doc() -> None:
    if akd is None:
        pytest.skip("Local-only audit_kb_doc.py under .agents/ is not present in CI")
    svgs = _iter_active_svgs()
    assert len(svgs) >= 470
    failures: list[str] = []
    for svg in svgs:
        errs, _ = akd.audit_svg(svg, min_font=11.5)
        failures.extend(errs)
    assert not failures, "\n".join(failures)


def test_bike_pendulum_04_three_loop_svg_regression() -> None:
    svg_path = FIGURES_DIR / "bike_pendulum_04_three_loop.svg"
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))

    # 1. Forbidden legacy orphan / corner dots
    forbidden_dots = [(280.0, 285.0), (460.0, 285.0), (630.0, 285.0)]
    for c in root.findall(f".//{SVG_NS}circle"):
        cx = _parse_float(c.attrib.get("cx"))
        cy = _parse_float(c.attrib.get("cy"))
        for fx, fy in forbidden_dots:
            assert math.hypot(cx - fx, cy - fy) > 3.0, (
                f"bike_pendulum_04_three_loop.svg 仍存在孤立/拐角冗余圆点 ({cx},{cy})"
            )

    # 2. No unbuffered text crossing solid lines/paths
    crossings = _collect_unbuffered_text_line_crossings(svg_path)
    assert not crossings, "\n".join(crossings)

    # 3. Arrow markers match stroke color and reach target box boundaries cleanly
    arrow_errs = _check_marker_arrows_reach_targets(svg_path, max_gap=3.5)
    assert not arrow_errs, "\n".join(arrow_errs)


def test_closed_mpc_wbc_2_fivebar_svg_regression() -> None:
    svg_path = FIGURES_DIR / "closed_mpc_wbc_2_fivebar.svg"
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))

    dashed_circles: list[tuple[float, float, float]] = []
    joint_circles: list[tuple[float, float]] = []
    for c in root.findall(f".//{SVG_NS}circle"):
        cx = _parse_float(c.attrib.get("cx"))
        cy = _parse_float(c.attrib.get("cy"))
        r = _parse_float(c.attrib.get("r"))
        if c.attrib.get("stroke-dasharray"):
            dashed_circles.append((cx, cy, r))
        elif 2.0 <= r <= 8.0:
            joint_circles.append((cx, cy))

    assert len(dashed_circles) == 2, f"期望 2 个虚线辅助圆，实际为 {len(dashed_circles)}"
    (x1, y1, r1), (x2, y2, r2) = dashed_circles
    d = math.hypot(x2 - x1, y2 - y1)
    assert abs(r1 - r2) < d < (r1 + r2), "两虚线圆未相交"

    a = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    h = math.sqrt(max(0.0, r1 * r1 - a * a))
    mx = x1 + a * (x2 - x1) / d
    my = y1 + a * (y2 - y1) / d
    ux, uy = -(y2 - y1) / d, (x2 - x1) / d
    inter1 = (mx + h * ux, my + h * uy)
    inter2 = (mx - h * ux, my - h * uy)

    # Find hinge dot closest to either intersection (lower hinge B)
    best_dist = min(
        min(math.hypot(jx - inter1[0], jy - inter1[1]), math.hypot(jx - inter2[0], jy - inter2[1]))
        for jx, jy in joint_circles
    )
    assert best_dist <= 2.0, (
        f"被动铰链 B 未落在两虚线圆精确交点处 (min dist={best_dist:.2f}px > 2.0px)"
    )

    # Label 'C' must not cross any link line
    crossings = _collect_unbuffered_text_line_crossings(svg_path)
    c_crossings = [e for e in crossings if "'C'" in e]
    assert not c_crossings, "\n".join(c_crossings)


def test_ch9_repaired_svgs_structural_regressions() -> None:
    plot_svgs = [
        "bike_pendulum_03_kcrit_schedule.svg",
        "wheel_leg_lqr3_zoh.svg",
        "static_balance_compatibility_line.svg",
        "research_rq_euler_vs_zoh.svg",
        "bike_stanley_if_gaussian.svg",
        "bike_stanley_if_figure8.svg",
    ]
    block_svgs = [
        "hwrt_timing_telemetry.svg",
        "wheel_leg_lqr3_deploy.svg",
        "closed_mpc_wbc_6_admm.svg",
        "ur5e_formula_dependency_map.svg",
        "bike_stanley_if_cascade.svg",
        "static_balance_subtraction_loop.svg",
    ]
    failures: list[str] = []
    for name in plot_svgs:
        svg_path = FIGURES_DIR / name
        assert svg_path.exists(), f"Missing SVG: {svg_path}"
        failures.extend(_collect_unbuffered_text_line_crossings(svg_path, ignore_axes=True))

    for name in block_svgs:
        svg_path = FIGURES_DIR / name
        assert svg_path.exists(), f"Missing SVG: {svg_path}"
        failures.extend(_collect_unbuffered_text_line_crossings(svg_path, ignore_axes=False))

    # Specific corner-dot checks
    forbidden_dots = {
        "wheel_leg_lqr3_deploy.svg": (90.0, 250.0),
        "static_balance_subtraction_loop.svg": (658.0, 222.0),
    }
    for svg_name, (fx, fy) in forbidden_dots.items():
        root = ET.fromstring((FIGURES_DIR / svg_name).read_text(encoding="utf-8"))
        for c in root.findall(f".//{SVG_NS}circle"):
            cx, cy = _parse_float(c.attrib.get("cx")), _parse_float(c.attrib.get("cy"))
            assert math.hypot(cx - fx, cy - fy) > 3.0, (
                f"{svg_name} 拐角 ({fx:.0f},{fy:.0f}) 不应保留冗余圆点"
            )

    for block_svg in (
        "closed_mpc_wbc_6_admm.svg",
        "ur5e_formula_dependency_map.svg",
        "bike_stanley_if_cascade.svg",
        "static_balance_subtraction_loop.svg",
    ):
        failures.extend(_check_marker_arrows_reach_targets(FIGURES_DIR / block_svg, max_gap=4.0))

    assert not failures, "\n".join(failures)


def test_all_svgs_marker_colors_match_strokes() -> None:
    failures: list[str] = []
    for svg_path in _iter_active_svgs():
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
        defs_els = {sub for d in root.findall(f".//{SVG_NS}defs") for sub in d.iter()}
        marker_colors: dict[str, str] = {}
        for m in root.findall(f".//{SVG_NS}marker"):
            mid = m.attrib.get("id", "")
            fills = [c.attrib.get("fill", "").lower() for c in m if c.attrib.get("fill")]
            if mid and fills:
                marker_colors[mid] = fills[0]
        for el in root.iter():
            if el in defs_els:
                continue
            m_end = el.attrib.get("marker-end", "")
            if not m_end:
                continue
            m_id = re.search(r"url\(#([^)]+)\)", m_end)
            stroke = el.attrib.get("stroke", "").lower()
            if m_id and m_id.group(1) in marker_colors and stroke:
                m_fill = marker_colors[m_id.group(1)]
                if not _colors_compatible(m_fill, stroke):
                    failures.append(
                        f"{svg_path.name}: 箭头 marker #{m_id.group(1)} 颜色 {m_fill} 与线色 {stroke} 不一致"
                    )
    assert not failures, "\n".join(failures)


def test_ch1_to_ch8_repaired_svgs_structural_regressions() -> None:
    block_svgs = [
        "ctrl_servo_three_loop.svg",
        "odometry_tf_tree_contract.svg",
        "pgo_loop_pipeline.svg",
        "ipm_as_active_set.svg",
        "ipm_as_mehrotra.svg",
        "sqp_iteration_loop.svg",
        "imu_preint_discrete_bias.svg",
        "fastlio2_architecture.svg",
        "vins_mono_architecture.svg",
        "ik_dls_loop.svg",
        "kfclassic_lqg_loop.svg",
        "ekf_nis_flow.svg",
    ]
    plot_and_geom_svgs = [
        "mahony_cross_error_geometry.svg",
        "ik_2r_dual_branches.svg",
        "nullspace_example_b.svg",
        "poe_2r_space_vs_body_twist.svg",
        "legged_odom_kinematic_geometry.svg",
        "ik_sing_pose_error.svg",
        "fk_2r_example_pose.svg",
        "eskf_exp_norm.svg",
        "ros2ocs2_06_inertia_triangle.svg",
        "ppo_clip_surrogate_pos_neg.svg",
        "srbd_zoh_vs_euler_pitch.svg",
    ]
    failures: list[str] = []
    for name in block_svgs:
        svg_path = FIGURES_DIR / name
        assert svg_path.exists(), f"Missing SVG: {svg_path}"
        failures.extend(_collect_unbuffered_text_line_crossings(svg_path, ignore_axes=False))
        failures.extend(_check_marker_arrows_reach_targets(svg_path, max_gap=4.0))

    for name in plot_and_geom_svgs:
        svg_path = FIGURES_DIR / name
        assert svg_path.exists(), f"Missing SVG: {svg_path}"
        failures.extend(_collect_unbuffered_text_line_crossings(svg_path, ignore_axes=True))

    forbidden_dots = {
        "ipm_as_mehrotra.svg": (100.0, 260.0),
        "sqp_iteration_loop.svg": (22.0, 225.0),
        "imu_preint_discrete_bias.svg": (498.0, 140.0),
        "kfclassic_lqg_loop.svg": (647.0, 205.0),
    }
    for svg_name, (fx, fy) in forbidden_dots.items():
        root = ET.fromstring((FIGURES_DIR / svg_name).read_text(encoding="utf-8"))
        for c in root.findall(f".//{SVG_NS}circle"):
            cx, cy = _parse_float(c.attrib.get("cx")), _parse_float(c.attrib.get("cy"))
            assert math.hypot(cx - fx, cy - fy) > 3.0, (
                f"{svg_name} 拐角 ({fx:.0f},{fy:.0f}) 不应保留冗余圆点"
            )

    assert not failures, "\n".join(failures)


# ---------------------------------------------------------------------------
# 2. Markdown caption numbering, body-text citations & same-section placement (R2)
# ---------------------------------------------------------------------------
def test_markdown_captions_consecutive_and_cited() -> None:
    mds = _iter_active_markdown_files()
    assert len(mds) == 145
    errors: list[str] = []

    for md in mds:
        figures, citations, parse_errs = _parse_md_figures_and_citations(md)
        errors.extend(parse_errs)
        for idx, fig in enumerate(figures, start=1):
            cap_num = fig["cap_num"]
            line = fig["line"]
            if cap_num is None:
                errors.append(f"{md}:{line}: 插图缺少紧随其后的 '*图 {idx} ...*' 图注")
                continue
            if cap_num != idx:
                errors.append(f"{md}:{line}: 图注编号不连续，期望 图 {idx}，实际 图 {cap_num}")
            if cap_num not in citations:
                errors.append(f"{md}:{line}: 图 {cap_num} ({fig['src']}) 在正文中从未被引用")

    assert not errors, "\n".join(errors)


def test_markdown_figure_placement_same_section() -> None:
    mds = _iter_active_markdown_files()
    errors: list[str] = []

    for md in mds:
        figures, citations, _ = _parse_md_figures_and_citations(md)
        for fig in figures:
            cap_num = fig["cap_num"]
            if not isinstance(cap_num, int):
                continue
            cites = citations.get(cap_num, [])
            if not cites:
                continue

            fig_h2 = fig["h2"]
            fig_h3 = fig["h3"]
            fig_line = int(fig["line"])  # type: ignore[arg-type]

            first_cite = cites[0]
            first_h2 = first_cite["h2"]
            first_h3 = first_cite["h3"]
            first_line = int(first_cite["line"])  # type: ignore[arg-type]

            same_h2_cites = [c for c in cites if c["h2"] == fig_h2]
            if not same_h2_cites:
                errors.append(
                    f"{md}:{fig_line}: 图 {cap_num} 跨节放置（位于 H2#{fig_h2}，但正文引用仅在 H2#{first_h2}）"
                )
                continue

            if first_h2 != fig_h2:
                errors.append(
                    f"{md}:{fig_line}: 图 {cap_num} 首次引用在 H2#{first_h2} (L{first_line})，却跨节放置在 H2#{fig_h2}"
                )
                continue

            if first_line > fig_line:
                # Figure placed before its first citation: must be in the same H3 and immediately explained
                if fig_h3 != first_h3 or abs(first_line - fig_line) > 15:
                    errors.append(
                        f"{md}:{fig_line}: 图 {cap_num} 置于首次引用与解释之前（图在 H3#{fig_h3} L{fig_line}，首引在 H3#{first_h3} L{first_line}）"
                    )

    assert not errors, "\n".join(errors)


# ---------------------------------------------------------------------------
# 3. Chapter 9 technical, symbolic, numerical & placement regressions (R3)
# ---------------------------------------------------------------------------
def test_ch9_technical_and_placement_regressions() -> None:
    ch9 = DOCS_DIR / "09_个人项目集合"

    # (a) 自平衡单车: 倒立摆机理与三环控制.md
    bike_pend = (ch9 / "1.自平衡单车" / "倒立摆机理与三环控制.md").read_text(encoding="utf-8")
    assert not re.search(r"差分求\s*\$\s*\\theta_m\s*\$", bike_pend), (
        "倒立摆机理与三环控制.md 仍误写 '差分求 $\\theta_m$'，应为角速度 $\\dot\\theta_m$"
    )
    assert re.search(r"\\dot\s*\{?\\theta\}?_m", bike_pend), (
        "倒立摆机理与三环控制.md 缺少 $\\dot\\theta_m$ 微分表述"
    )
    raw_spd_idx = bike_pend.find("raw_spd")
    assert raw_spd_idx != -1
    raw_spd_ctx = bike_pend[max(0, raw_spd_idx - 120) : raw_spd_idx + 260]
    assert ("10 ms" in raw_spd_ctx or "10\\ \\mathrm{ms}" in raw_spd_ctx) and (
        "脉冲" in raw_spd_ctx or "counts" in raw_spd_ctx
    ), "raw_spd 定义处缺少 10 ms 采样周期内脉冲增量的量纲说明"

    # (b) 自平衡单车: Stanley转向接口改造与科三抗扰.md
    stanley = (ch9 / "1.自平衡单车" / "Stanley转向接口改造与科三抗扰.md").read_text(encoding="utf-8")
    assert "17.56" in stanley and "26.51" in stanley, (
        "Stanley转向接口改造与科三抗扰.md 须同时写明单包络 17.56° 与三锥桶中点叠加 26.51°"
    )

    # (c) 十二自由度并联腿四足: 闭链动力学与MPC_WBC核心算法.md
    quad_path = ch9 / "2.十二自由度并联腿四足" / "闭链动力学与MPC_WBC核心算法.md"
    quad_text = quad_path.read_text(encoding="utf-8")
    assert "L_{\\mathrm{2D}}" in quad_text and "p_{\\mathrm{2D}}" in quad_text, (
        "闭链动力学与MPC_WBC核心算法.md §1.1 须统一定义并衔接 L_{\\mathrm{2D}} 与 p_{\\mathrm{2D}}"
    )
    assert not re.search(r"(?:\\operatorname\{atan2\}|atan2)\(\\pm\s*y_d,\s*\\pm", quad_text), (
        "闭链动力学与MPC_WBC核心算法.md §1.2 不得使用含糊的双 \\pm atan2，须写明配对分支"
    )
    assert "k_z x_d - k_x z_d" in quad_text and "-(k_z x_d - k_x z_d)" in quad_text, (
        "闭链动力学与MPC_WBC核心算法.md §1.2 缺少配对的 theta_3^(1,2) 分支"
    )
    assert ("S_{\\mathrm{FL}}" in quad_text or "S_{\\text{FL}}" in quad_text) and (
        "(0, -0.05, +0.23)" in quad_text or "(0,-0.05,+0.23)" in quad_text
    ), "闭链动力学与MPC_WBC核心算法.md 缺少 FL 机身 FLU 到局部腿系 (0, -0.05, +0.23) 的映射说明"

    quad_lines = quad_text.splitlines()
    cite_l = next((i + 1 for i, l in enumerate(quad_lines) if "图 1" in l and not l.lstrip().startswith("*图")), None)
    img_l = next((i + 1 for i, l in enumerate(quad_lines) if "closed_mpc_wbc_2_fivebar.svg" in l), None)
    sec12_l = next((i + 1 for i, l in enumerate(quad_lines) if l.startswith("### 1.2")), len(quad_lines))
    assert cite_l is not None and img_l is not None
    assert img_l < sec12_l and abs(img_l - cite_l) <= 20, (
        f"Screenshot 3 回归：图 1 (L{img_l}) 须紧邻 §1.1 首引 (L{cite_l}) 放置，不得拖延至整段 3D 矩阵之后"
    )

    # (d) 六状态轮腿LQR: 系统构型与拉格朗日动力学建模.md
    wl_dyn = (ch9 / "3.六状态轮腿LQR" / "系统构型与拉格朗日动力学建模.md").read_text(encoding="utf-8")
    assert not re.search(r"T_w\s*=\s*\\frac|\\mathcal\s*L\s*=\s*T_w", wl_dyn), (
        "系统构型与拉格朗日动力学建模.md 存在符号冲突：动能项仍使用 T_w（与轮毂力矩 T_w 冲突）"
    )
    assert "\\delta W" in wl_dyn and "T_w" in wl_dyn, (
        "系统构型与拉格朗日动力学建模.md 虚功输入应保留轮毂力矩 T_w"
    )

    # (e) 六轴机械臂UR5e: 公式排障与抓取仿真验证.md
    ur5e = (ch9 / "4.六轴机械臂UR5e" / "公式排障与抓取仿真验证.md").read_text(encoding="utf-8")
    assert "由第 13 式代入式 (1)" not in ur5e, (
        "公式排障与抓取仿真验证.md 仍存在错误交叉引用 '由第 13 式代入式 (1)'"
    )
    for idx in range(1, 16):
        code = f"E{idx:02d}"
        # E02 解析侧已由 Python 复算（test_ur5e_2r_baseline_and_cross_engine_consistency_checks），
        # 仅刚体库对照未做；保留这一更如实的细分状态，不压成笼统的「待确认」。
        if idx == 2:
            expected = "解析侧已由 Python 复算，刚体库对照待确认"
        else:
            expected = "待确认" if idx <= 3 else ("未确认" if idx <= 9 else "未运行")
        m_row = re.search(rf"^\|\s*`{code}`\s*\|.*\|\s*{expected}\s*\|\s*$", ur5e, re.M)
        assert m_row is not None, (
            f"公式排障与抓取仿真验证.md 须严格保留 {code} 的未实测状态 '{expected}'"
        )


# ---------------------------------------------------------------------------
# 4. Built-HTML Gate 2 checks (MathJax <= 72ex & #fragment resolution)
# ---------------------------------------------------------------------------
def audit_built_html_integrity(max_ex: float = 72.0) -> list[str]:
    if not DIST_DIR.exists():
        return [f"Built dist directory does not exist: {DIST_DIR}"]

    errors: list[str] = []
    html_files = sorted(DIST_DIR.rglob("*.html"))

    # 1. Display and inline MathJax width check + visible <main> literal '$' leak check
    mjx_container_re = re.compile(
        r"<mjx-container\b([^>]*)>(.*?)</mjx-container>",
        re.S,
    )
    min_w_re = re.compile(r"min-width:\s*([0-9]+(?:\.[0-9]+)?)ex")
    svg_w_re = re.compile(r'<svg\b[^>]*\bwidth="([0-9]+(?:\.[0-9]+)?)ex"')
    main_re = re.compile(r"<main\b[^>]*>(.*?)</main>", re.S | re.I)
    strip_nonprose_re = re.compile(
        r"<(mjx-container|code|pre|script|style|svg)\b[^>]*>.*?</\1>",
        re.S | re.I,
    )
    html_tag_re = re.compile(r"<[^>]+>")

    for hp in html_files:
        html = hp.read_text(encoding="utf-8")
        rel = hp.relative_to(DIST_DIR)
        for m in mjx_container_re.finditer(html):
            attrs, inner = m.group(1), m.group(2)
            is_display = bool(re.search(r'\bdisplay="true"', attrs))
            widths: list[float] = []
            m_mw = min_w_re.search(attrs)
            if m_mw:
                widths.append(float(m_mw.group(1)))
            m_sw = svg_w_re.search(inner)
            if m_sw:
                widths.append(float(m_sw.group(1)))
            if widths and max(widths) > max_ex:
                kind = "display" if is_display else "inline"
                errors.append(
                    f"[MATH_WIDTH] {rel}: {kind} equation width {max(widths):.2f}ex > {max_ex:.1f}ex"
                )

        m_main = main_re.search(html)
        scope = m_main.group(1) if m_main else html
        while True:
            stripped_scope, n_sub = strip_nonprose_re.subn(" ", scope)
            scope = stripped_scope
            if n_sub == 0:
                break
        visible_text = html_tag_re.sub(" ", scope)
        if "$" in visible_text:
            errors.append(f"[HTML_DOLLAR_LEAK] {rel}: unrendered '$' found in visible <main> text")

    # 2. Internal #fragment anchor resolution across all active .md files
    id_cache: dict[Path, set[str]] = {}

    def get_ids(target_md: Path) -> set[str]:
        rel_md = target_md.relative_to(DOCS_DIR)
        html_path = (DIST_DIR / rel_md).with_suffix(".html")
        if html_path not in id_cache:
            if not html_path.exists():
                id_cache[html_path] = set()
            else:
                content = html_path.read_text(encoding="utf-8")
                id_cache[html_path] = set(re.findall(r'\bid="([^"]+)"', content))
        return id_cache[html_path]

    for md in _iter_active_markdown_files():
        clean = _strip_fenced_code(md.read_text(encoding="utf-8").splitlines())
        for lineno, line in clean:
            for m in LINK_RE.finditer(line):
                raw_target = m.group(1).strip().split()[0]
                if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
                    continue
                if "#" not in raw_target:
                    continue
                path_part, frag = raw_target.split("#", 1)
                frag = urllib.parse.unquote(frag)
                if not frag:
                    continue
                if not path_part:
                    target_md = md
                else:
                    target_md = (md.parent / urllib.parse.unquote(path_part)).resolve()
                    if target_md.is_dir():
                        target_md = target_md / "index.md"
                if not target_md.exists():
                    errors.append(f"[BROKEN_ANCHOR_TARGET] {md}:{lineno}: {raw_target}")
                    continue
                ids = get_ids(target_md)
                if frag not in ids:
                    errors.append(
                        f"[BROKEN_ANCHOR] {md.relative_to(DOCS_DIR)}:{lineno}: #{frag} 在 {target_md.name} 构建产物中无匹配 id"
                    )

    return errors


def test_built_html_math_width_and_fragments() -> None:
    if os.environ.get("KB_CHECK_DIST") != "1":
        pytest.skip("Set KB_CHECK_DIST=1 after `npm run build` to run built-HTML MathJax width & #fragment checks")
    errors = audit_built_html_integrity(max_ex=72.0)
    assert not errors, "\n".join(errors)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify built HTML MathJax widths and #fragment anchors.")
    parser.add_argument("--dist", action="store_true", help="Run built-HTML Gate 2 checks")
    parser.add_argument("--max-ex", type=float, default=72.0, help="Max allowed display/inline equation width in ex")
    args = parser.parse_args()
    if args.dist:
        errs = audit_built_html_integrity(max_ex=args.max_ex)
        if errs:
            print("\n".join(errs), file=sys.stderr)
            return 1
        print(
            f"[DIST CHECK PASS] All built HTML display & inline equations <= {args.max_ex:.1f}ex, "
            "0 unrendered '$' leaks, and all #fragment anchors resolve."
        )
        return 0
    return pytest.main([__file__, "-p", "no:cacheprovider", "-q"])


if __name__ == "__main__":
    raise SystemExit(main())
