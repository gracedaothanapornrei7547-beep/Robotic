"""Upgrade all 25 Chapter 3 SVG figures to conform to robotics-kb-authoring specs.

Upgrades:
1. Scales 720px-wide canvases up to 920px-wide spacious cards (rx=12, #f8fafc background)
   with a subtle indigo-accented title header bar matching extra.css (.derivation-heading).
2. Unifies typography to the official CJK sans-serif font stack and guarantees
   min font-size >= 12.0px across all <text> nodes without inserting newlines inside <text>.
3. Harmonizes colors to the official site palette (indigo #6d28d9, teal #0d9488,
   cobalt #2563eb, amber #d97706, rose #e11d48, slate #0f172a/#334155/#64748b) and
   elevates inner summary cards to crisp white (#ffffff) on #f8fafc canvas.
4. Fixes known text overlap and canvas boundary issues in Chapter 3 SVGs.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
CH03_DIR = ROOT_DIR / "docs" / "03_数值优化与求解器"
FIG_DIR = ROOT_DIR / "docs" / "assets" / "figures"

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

FONT_STACK = "'Noto Sans CJK SC', 'Microsoft YaHei', 'PingFang SC', 'Segoe UI', sans-serif"

COLOR_MAP = {
    "#059669": "#0d9488",
    "#047857": "#0f766e",
    "#065f46": "#0f766e",
    "#ecfdf5": "#f0fdfa",
    "#6ee7b7": "#5eead4",
    "#a7f3d0": "#99f6e4",
    "#dc2626": "#e11d48",
    "#b91c1c": "#be123c",
    "#fef2f2": "#fff1f2",
    "#fca5a5": "#fda4af",
}


def _map_color(val: str | None) -> str | None:
    if not val:
        return val
    low = val.strip().lower()
    return COLOR_MAP.get(low, val)


def _scale_num(val: float, factor: float, offset: float = 0.0) -> str:
    res = val * factor + offset
    return f"{res:.1f}" if abs(res - round(res)) > 0.05 else f"{round(res):.0f}"


def _scale_points(pts_str: str, sx: float, sy: float, ox: float, oy: float) -> str:
    pairs = re.findall(r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)", pts_str)
    out = []
    for xs, ys in pairs:
        nx = float(xs) * sx + ox
        ny = float(ys) * sy + oy
        out.append(f"{nx:.1f},{ny:.1f}")
    return " ".join(out)


def _scale_path_d(d: str, sx: float, sy: float, ox: float, oy: float) -> str:
    tokens = re.findall(r"[MLQCSHVTZmlqcshvtzAa]|-?\d+(?:\.\d+)?", d)
    out: list[str] = []
    cmd = ""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if re.match(r"^[MLQCSHVTZmlqcshvtzAa]$", tok):
            cmd = tok
            out.append(cmd)
            i += 1
            continue
        if cmd in ("M", "L", "T"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            out.extend([f"{x * sx + ox:.1f}", f"{y * sy + oy:.1f}"])
            i += 2
            if cmd == "M":
                cmd = "L"
        elif cmd in ("Q", "S"):
            x1, y1, x, y = map(float, tokens[i : i + 4])
            out.extend([
                f"{x1 * sx + ox:.1f}", f"{y1 * sy + oy:.1f}",
                f"{x * sx + ox:.1f}", f"{y * sy + oy:.1f}",
            ])
            i += 4
        elif cmd == "C":
            x1, y1, x2, y2, x, y = map(float, tokens[i : i + 6])
            out.extend([
                f"{x1 * sx + ox:.1f}", f"{y1 * sy + oy:.1f}",
                f"{x2 * sx + ox:.1f}", f"{y2 * sy + oy:.1f}",
                f"{x * sx + ox:.1f}", f"{y * sy + oy:.1f}",
            ])
            i += 6
        elif cmd == "A":
            rx, ry, rot, laf, sf, x, y = map(float, tokens[i : i + 7])
            out.extend([
                f"{rx * sx:.1f}", f"{ry * sy:.1f}", f"{rot:g}",
                f"{int(laf)}", f"{int(sf)}",
                f"{x * sx + ox:.1f}", f"{y * sy + oy:.1f}",
            ])
            i += 7
        elif cmd == "H":
            x = float(tokens[i])
            out.append(f"{x * sx + ox:.1f}")
            i += 1
        elif cmd == "V":
            y = float(tokens[i])
            out.append(f"{y * sy + oy:.1f}")
            i += 1
        elif cmd in ("m", "l", "t"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            out.extend([f"{x * sx:.1f}", f"{y * sy:.1f}"])
            i += 2
        elif cmd in ("q", "s"):
            x1, y1, x, y = map(float, tokens[i : i + 4])
            out.extend([
                f"{x1 * sx:.1f}", f"{y1 * sy:.1f}",
                f"{x * sx:.1f}", f"{y * sy:.1f}",
            ])
            i += 4
        elif cmd == "c":
            x1, y1, x2, y2, x, y = map(float, tokens[i : i + 6])
            out.extend([
                f"{x1 * sx:.1f}", f"{y1 * sy:.1f}",
                f"{x2 * sx:.1f}", f"{y2 * sy:.1f}",
                f"{x * sx:.1f}", f"{y * sy:.1f}",
            ])
            i += 6
        elif cmd == "a":
            rx, ry, rot, laf, sf, x, y = map(float, tokens[i : i + 7])
            out.extend([
                f"{rx * sx:.1f}", f"{ry * sy:.1f}", f"{rot:g}",
                f"{int(laf)}", f"{int(sf)}",
                f"{x * sx:.1f}", f"{y * sy:.1f}",
            ])
            i += 7
        else:
            out.append(tok)
            i += 1
    return " ".join(out)


def _upgrade_font_size(raw: str | None, is_tspan: bool = False) -> str | None:
    if not raw:
        return raw
    m = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)", raw)
    if not m:
        return raw
    fs = float(m.group(1))
    if is_tspan:
        new_fs = max(9.5, round(fs * 1.15, 1))
        return f"{new_fs:g}"
    if fs >= 13.8:
        return "15.5"
    if fs >= 12.4:
        return "14"
    if fs >= 11.9:
        return "13"
    if fs >= 11.3:
        return "12.5"
    return "12"


def _strip_text_internal_newlines(root: ET.Element) -> None:
    """Remove any indentation newlines inside <text> and <tspan> nodes."""
    ns = f"{{{SVG_NS}}}"
    for t in root.findall(f".//{ns}text"):
        if t.text:
            t.text = re.sub(r"\s*\n\s*", "", t.text)
        for child in t:
            if child.text:
                child.text = re.sub(r"\s*\n\s*", "", child.text)
            if child.tail:
                child.tail = re.sub(r"\s*\n\s*", "", child.tail)


def _format_svg_xml(root: ET.Element) -> str:
    """Pretty-print SVG without adding newlines inside <text> elements."""
    def _indent_elem(elem: ET.Element, level: int = 0) -> None:
        tag = elem.tag.split("}")[-1]
        if tag == "text":
            # Never indent inside <text> so <tspan> text stays inline!
            return
        i = "\n" + "  " * level
        if len(elem):
            if not elem.text or not elem.text.strip():
                elem.text = i + "  "
            for idx, child in enumerate(elem):
                _indent_elem(child, level + 1)
                if not child.tail or not child.tail.strip():
                    child.tail = i + ("  " if idx < len(elem) - 1 else "")
        else:
            if level and (not elem.tail or not elem.tail.strip()):
                elem.tail = i

    _indent_elem(root, 0)
    return ET.tostring(root, encoding="unicode") + "\n"


def _apply_targeted_fixes(filename: str, root: ET.Element) -> None:
    """Fix specific text overlap or boundary issues in upgraded SVGs."""
    ns = f"{{{SVG_NS}}}"
    texts = root.findall(f".//{ns}text")

    if filename == "gn_sqp_manifold_repair.svg":
        for t in texts:
            full = "".join(t.itertext())
            if "P* (1.225, 1.500)" in full:
                t.attrib["x"] = "456"
                t.attrib["y"] = "84"
                t.attrib["text-anchor"] = "end"

    elif filename == "ipm_central_path_mehrotra.svg":
        for t in texts:
            full = "".join(t.itertext())
            if "普通牛顿 2 步" in full:
                t.attrib["x"] = "285"
                t.attrib["y"] = "102"
            elif "w(0)" in full:
                t.attrib["x"] = "476"
                t.attrib["y"] = "96"

    elif filename == "qp_kkt_boundary_balance.svg":
        for t in texts:
            full = "".join(t.itertext())
            if "1. 驻点:" in full:
                t.attrib["font-size"] = "12"
                t.attrib["x"] = "584"
            elif "-∇J = [1, 1]" in full:
                t.attrib["x"] = "332"
                t.attrib["y"] = "136"
            elif "xunc" in full:
                t.attrib["x"] = "446"
                t.attrib["y"] = "132"
        for r in root.findall(f".//{ns}rect"):
            x = float(r.attrib.get("x", "0"))
            w = float(r.attrib.get("width", "0"))
            if 560 <= x <= 590 and w > 250:
                r.attrib["x"] = "572"
                r.attrib["width"] = "330"


def upgrade_svg_file(path: Path) -> bool:
    raw_text = path.read_text(encoding="utf-8")
    root = ET.fromstring(raw_text)

    vb = root.attrib.get("viewBox", "0 0 720 250")
    vb_parts = [float(p) for p in re.split(r"[\s,]+", vb.strip()) if p]
    vb_x, vb_y, vb_w, vb_h = vb_parts

    # If already upgraded to 920px, just clean internal text newlines & apply fixes
    if vb_w >= 900:
        _strip_text_internal_newlines(root)
        _apply_targeted_fixes(path.name, root)
        path.write_text(_format_svg_xml(root), encoding="utf-8")
        return True

    target_w = 920.0
    sx = target_w / vb_w
    sy = sx
    top_pad = 12.0
    bot_pad = 10.0
    target_h = round(vb_h * sy + top_pad + bot_pad)

    root.attrib["viewBox"] = f"0 0 {int(target_w)} {int(target_h)}"
    root.attrib["width"] = str(int(target_w))
    root.attrib["height"] = str(int(target_h))
    root.attrib["style"] = f"font-family: {FONT_STACK};"

    ns = f"{{{SVG_NS}}}"

    outer_rect: ET.Element | None = None
    title_text: ET.Element | None = None
    for child in list(root):
        tag = child.tag.split("}")[-1]
        if tag == "rect" and outer_rect is None:
            rw = float(child.attrib.get("width", "0"))
            if rw >= vb_w - 20:
                outer_rect = child
        elif tag == "text" and title_text is None:
            ty = float(child.attrib.get("y", "999"))
            if ty <= 40:
                title_text = child

    def transform_elem(elem: ET.Element, in_marker: bool = False) -> None:
        tag = elem.tag.split("}")[-1]

        for attr in ("fill", "stroke"):
            if attr in elem.attrib:
                elem.attrib[attr] = _map_color(elem.attrib[attr]) or elem.attrib[attr]

        if tag == "marker":
            for c in elem:
                transform_elem(c, in_marker=True)
            return

        if in_marker:
            for c in elem:
                transform_elem(c, in_marker=True)
            return

        if elem is outer_rect:
            elem.attrib["x"] = "4"
            elem.attrib["y"] = "4"
            elem.attrib["width"] = str(int(target_w - 8))
            elem.attrib["height"] = str(int(target_h - 8))
            elem.attrib["rx"] = "12"
            elem.attrib["fill"] = "#f8fafc"
            elem.attrib["stroke"] = "#cbd5e1"
            elem.attrib["stroke-width"] = "1.5"
            return

        if tag == "rect":
            x = float(elem.attrib.get("x", "0"))
            y = float(elem.attrib.get("y", "0"))
            w = float(elem.attrib.get("width", "0"))
            h = float(elem.attrib.get("height", "0"))
            elem.attrib["x"] = _scale_num(x, sx)
            elem.attrib["y"] = _scale_num(y, sy, top_pad)
            elem.attrib["width"] = _scale_num(w, sx)
            elem.attrib["height"] = _scale_num(h, sy)
            if "rx" in elem.attrib:
                elem.attrib["rx"] = _scale_num(float(elem.attrib["rx"]), 1.2)
            if elem.attrib.get("fill", "").lower() == "#f8fafc":
                elem.attrib["fill"] = "#ffffff"
                if elem.attrib.get("stroke", "").lower() == "#e2e8f0":
                    elem.attrib["stroke"] = "#cbd5e1"
                    elem.attrib["stroke-width"] = "1.2"

        elif tag == "line":
            for k in ("x1", "x2"):
                if k in elem.attrib:
                    elem.attrib[k] = _scale_num(float(elem.attrib[k]), sx)
            for k in ("y1", "y2"):
                if k in elem.attrib:
                    elem.attrib[k] = _scale_num(float(elem.attrib[k]), sy, top_pad)

        elif tag == "circle":
            if "cx" in elem.attrib:
                elem.attrib["cx"] = _scale_num(float(elem.attrib["cx"]), sx)
            if "cy" in elem.attrib:
                elem.attrib["cy"] = _scale_num(float(elem.attrib["cy"]), sy, top_pad)
            if "r" in elem.attrib:
                elem.attrib["r"] = _scale_num(float(elem.attrib["r"]), 1.15)

        elif tag == "ellipse":
            if "cx" in elem.attrib:
                elem.attrib["cx"] = _scale_num(float(elem.attrib["cx"]), sx)
            if "cy" in elem.attrib:
                elem.attrib["cy"] = _scale_num(float(elem.attrib["cy"]), sy, top_pad)
            if "rx" in elem.attrib:
                elem.attrib["rx"] = _scale_num(float(elem.attrib["rx"]), sx)
            if "ry" in elem.attrib:
                elem.attrib["ry"] = _scale_num(float(elem.attrib["ry"]), sy)
            if "transform" in elem.attrib:
                m = re.match(r"rotate\(\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*\)", elem.attrib["transform"])
                if m:
                    ang, rcx, rcy = map(float, m.groups())
                    elem.attrib["transform"] = f"rotate({ang:g} {rcx * sx:.1f} {rcy * sy + top_pad:.1f})"

        elif tag in ("polyline", "polygon"):
            if "points" in elem.attrib:
                elem.attrib["points"] = _scale_points(elem.attrib["points"], sx, sy, 0.0, top_pad)

        elif tag == "path":
            if "d" in elem.attrib:
                elem.attrib["d"] = _scale_path_d(elem.attrib["d"], sx, sy, 0.0, top_pad)

        elif tag == "text":
            if "x" in elem.attrib:
                x_val = float(elem.attrib["x"])
                if elem is title_text:
                    elem.attrib["x"] = "34"
                else:
                    elem.attrib["x"] = _scale_num(x_val, sx)
            if "y" in elem.attrib:
                y_val = float(elem.attrib["y"])
                if elem is title_text:
                    elem.attrib["y"] = "34"
                else:
                    elem.attrib["y"] = _scale_num(y_val, sy, top_pad)
            if "font-family" in elem.attrib:
                elem.attrib["font-family"] = FONT_STACK
            elem.attrib["font-size"] = _upgrade_font_size(elem.attrib.get("font-size", "12"), is_tspan=False) or "12.5"
            if "transform" in elem.attrib:
                m = re.match(r"rotate\(\s*(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s*\)", elem.attrib["transform"])
                if m:
                    ang, rcx, rcy = map(float, m.groups())
                    elem.attrib["transform"] = f"rotate({ang:g} {rcx * sx:.1f} {rcy * sy + top_pad:.1f})"

        elif tag == "tspan":
            if "font-size" in elem.attrib:
                elem.attrib["font-size"] = _upgrade_font_size(elem.attrib["font-size"], is_tspan=True) or "10"
            if "dy" in elem.attrib:
                elem.attrib["dy"] = _scale_num(float(elem.attrib["dy"]), 1.15)
            if "dx" in elem.attrib:
                elem.attrib["dx"] = _scale_num(float(elem.attrib["dx"]), 1.15)

        for c in elem:
            transform_elem(c, in_marker=False)

    for child in list(root):
        transform_elem(child)

    if outer_rect is not None and title_text is not None:
        idx = list(root).index(outer_rect)
        header_bg = ET.Element(f"{ns}rect", {
            "x": "5",
            "y": "5",
            "width": str(int(target_w - 10)),
            "height": "44",
            "rx": "11",
            "fill": "#f1f5f9",
            "stroke": "none",
        })
        header_line = ET.Element(f"{ns}line", {
            "x1": "5",
            "y1": "49",
            "x2": str(int(target_w - 5)),
            "y2": "49",
            "stroke": "#e2e8f0",
            "stroke-width": "1.2",
        })
        accent_bar = ET.Element(f"{ns}rect", {
            "x": "20",
            "y": "16",
            "width": "4.5",
            "height": "22",
            "rx": "2.2",
            "fill": "#6d28d9",
        })
        root.insert(idx + 1, header_bg)
        root.insert(idx + 2, header_line)
        root.insert(idx + 3, accent_bar)

    _strip_text_internal_newlines(root)
    _apply_targeted_fixes(path.name, root)
    path.write_text(_format_svg_xml(root), encoding="utf-8")
    return True


def main() -> None:
    svgs = sorted(set(
        FIG_DIR / m
        for md in CH03_DIR.rglob("*.md")
        for m in re.findall(r"assets/figures/([^)\s]+\.svg)", md.read_text(encoding="utf-8"))
    ))
    upgraded = 0
    for svg in svgs:
        if svg.exists() and upgrade_svg_file(svg):
            upgraded += 1
            print(f"[UPGRADED] {svg.name}")
    print(f"Total upgraded: {upgraded}/{len(svgs)}")


if __name__ == "__main__":
    main()
