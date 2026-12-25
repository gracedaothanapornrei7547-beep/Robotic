#!/usr/bin/env python3
"""校验 docs/ 下的相对链接、排版语法红线（禁止 \\[ \\(、<a id>、超宽并排公式）及 progress.yaml 有效性。"""

from __future__ import annotations

import re
import sys
import urllib.parse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
PROGRESS_FILE = ROOT / "progress.yaml"

VALID_TYPES = {"theory", "algo", "eng", "paper", "project"}
VALID_MASTERY = {"L0", "L1", "L2", "L3", "L4", "L5"}
VALID_VERIFIED = {"derivation", "python", "sim", "real"}

FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
LINK_RE = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(([^)]+)\)")
ANCHOR_RE = re.compile(r'<a\s+id=["\'][^"\']+["\']', re.IGNORECASE)
SIDE_BY_SIDE_MAT_RE = re.compile(
    r"\\end\{[bpv]matrix\}.*?(?:,|\\quad|\\qquad).*?\\begin\{[bpv]matrix\}"
)


def _remove_inline_code(line: str) -> str:
    out: list[str] = []
    i = 0
    n = len(line)
    while i < n:
        if line[i] == "`":
            ticks = 0
            j = i
            while j < n and line[j] == "`":
                ticks += 1
                j += 1
            close_idx = line.find("`" * ticks, j)
            if close_idx != -1:
                i = close_idx + ticks
                continue
        out.append(line[i])
        i += 1
    return "".join(out)


def strip_code(text: str) -> list[tuple[int, str]]:
    """返回非代码块、去除行内反引号后的 (行号, 文本) 列表。"""
    lines = text.splitlines()
    result: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for idx, line in enumerate(lines):
        if not in_fence:
            m = FENCE_RE.match(line)
            if m:
                in_fence = True
                fence_char = m.group(1)[0]
                fence_len = len(m.group(1))
                continue
            result.append((idx + 1, _remove_inline_code(line)))
        else:
            if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                in_fence = False
    return result


def has_forbidden_math_delimiter(line: str) -> list[str]:
    """检测行内是否残留 \\[ 或 \\(，严格跳过 \\\\（如 \\\\[6pt]）。"""
    hits: list[str] = []
    i = 0
    n = len(line)
    while i < n - 1:
        if line[i : i + 2] == "\\\\":
            i += 2
            continue
        if line[i : i + 2] in {"\\[", "\\("}:
            hits.append(line[i : i + 2])
            i += 2
            continue
        i += 1
    return hits


def _split_visual_math_rows(block: str) -> list[str]:
    """按矩阵环境外部的顶层 '\\\\' 拆分块级公式中的视觉显示行。"""
    rows: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    n = len(block)
    while i < n:
        if (
            block.startswith("\\begin{bmatrix}", i)
            or block.startswith("\\begin{pmatrix}", i)
            or block.startswith("\\begin{vmatrix}", i)
        ):
            depth += 1
        elif (
            block.startswith("\\end{bmatrix}", i)
            or block.startswith("\\end{pmatrix}", i)
            or block.startswith("\\end{vmatrix}", i)
        ):
            depth = max(0, depth - 1)
        if depth == 0 and block[i : i + 2] == "\\\\":
            rows.append("".join(cur))
            cur = []
            i += 2
            m_opt = re.match(r"\[[^\]]*\]", block[i:])
            if m_opt:
                i += len(m_opt.group(0))
            continue
        cur.append(block[i])
        i += 1
    if cur:
        rows.append("".join(cur))
    return rows


def check_wide_display_math(md: Path, clean_lines: list[tuple[int, str]]) -> list[str]:
    """检查 $$...$$ 块内是否存在横向并排多矩阵或超宽单行公式（易触发页面滚动条）。"""
    errors: list[str] = []
    admon_start_re = re.compile(r"^(!{3}|\?{3}\+?)\s+[a-zA-Z0-9_-]+")
    in_admonition = False
    in_math = False
    start_lineno = 0
    buf: list[str] = []

    for lineno, line in clean_lines:
        if not in_math:
            if admon_start_re.match(line):
                in_admonition = True
            elif in_admonition and line.strip() != "" and not line.startswith("    "):
                in_admonition = False

        valid_delim = (line == "    $$") if in_admonition else (line == "$$")
        if "$$" in line and not valid_delim:
            errors.append(
                f"{md}:{lineno}: 块公式定界符 $$ 必须无缩进且独立成行（避免在列表中触发渲染异常）"
            )
        if line.strip() == "$$":
            if not in_math:
                in_math = True
                start_lineno = lineno
                buf = []
            else:
                in_math = False
                block = "\n".join(buf)
                for row in _split_visual_math_rows(block):
                    flat = " ".join(row.split())
                    if SIDE_BY_SIDE_MAT_RE.search(flat):
                        errors.append(
                            f"{md}:{start_lineno}: 块公式单行内并排多个矩阵，请改用 aligned 分行"
                        )
                    elif (
                        "\\qquad" in flat
                        or (
                            "\\quad" in flat
                            and not re.match(r"^&\s*\\quad\b", flat.lstrip())
                        )
                    ) and len(flat) > 95:
                        errors.append(
                            f"{md}:{start_lineno}: 块公式单行含 \\quad/\\qquad 且过宽 (len={len(flat)})，请分行"
                        )
        elif in_math:
            buf.append(line)
    return errors


def check_ordered_list_math_breaks(md: Path, clean_lines: list[tuple[int, str]]) -> list[str]:
    """检测有序列表中间插入独立 $$ 块导致下一项在 HTML 中从 1 重新编号的问题。"""
    errors: list[str] = []
    ol_re = re.compile(r"^(\d+)\.\s+")
    last_ol_lineno: int | None = None
    saw_math_since_ol = False

    for lineno, line in clean_lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            last_ol_lineno = None
            saw_math_since_ol = False
            continue
        if stripped == "$$" and last_ol_lineno is not None:
            saw_math_since_ol = True
            continue
        m = ol_re.match(line)
        if m:
            num = int(m.group(1))
            if (
                num > 1
                and last_ol_lineno is not None
                and saw_math_since_ol
                and (lineno - last_ol_lineno) <= 25
            ):
                errors.append(
                    f"{md}:{lineno}: 有序列表第 {num} 项前被块公式 $$ 打断导致网页重新从 1 编号，请改为加粗步骤标题"
                )
            last_ol_lineno = lineno
            saw_math_since_ol = False
    return errors


def check_katex_syntax(md: Path, clean_lines: list[tuple[int, str]]) -> list[str]:
    """检查 KaTeX/LaTeX 常见解析错误：\\boxed{} 含 &、花括号未配对、\\left/\\right 与环境不配对。"""
    errors: list[str] = []
    math_blocks: list[tuple[int, str]] = []
    in_block = False
    block_start = 0
    buf: list[str] = []

    inline_re = re.compile(r"(?<!\\)\$(?!\$)(.+?)(?<!\\)\$")
    nested_env_re = re.compile(
        r"\\begin\{(aligned|bmatrix|pmatrix|vmatrix|cases|gathered)\}.*?\\end\{\1\}",
        re.S,
    )
    lr_re = re.compile(r"\\(left|right)(?=[^a-zA-Z]|$)")
    env_re = re.compile(r"\\(begin|end)\{([^}]+)\}")

    for lineno, line in clean_lines:
        if line.strip() == "$$":
            if not in_block:
                in_block = True
                block_start = lineno
                buf = []
            else:
                in_block = False
                math_blocks.append((block_start, "\n".join(buf)))
        elif in_block:
            buf.append(line)
        else:
            for m in inline_re.finditer(line):
                math_blocks.append((lineno, m.group(1)))

    for lineno, math in math_blocks:
        # 1. 检查 \boxed{...} 内部（剔除嵌套环境后）是否误含对齐符 &
        pos = 0
        while True:
            idx = math.find("\\boxed{", pos)
            if idx == -1:
                break
            depth = 0
            j = idx + len("\\boxed")
            while j < len(math):
                ch = math[j]
                if ch == "\\" and j + 1 < len(math) and math[j + 1] in "\\{}":
                    j += 2
                    continue
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            inner = math[idx + len("\\boxed{") : j]
            stripped_inner = nested_env_re.sub("", inner)
            if re.search(r"(?<!\\)&", stripped_inner):
                errors.append(
                    f"{md}:{lineno}: \\boxed{{...}} 内部禁止出现对齐符 &（KaTeX 将报 ParseError）"
                )
            pos = j + 1

        # 2. 检查非转义花括号配对
        brace_depth = 0
        k = 0
        while k < len(math):
            if math[k] == "\\" and k + 1 < len(math) and math[k + 1] in "\\{}":
                k += 2
                continue
            if math[k] == "{":
                brace_depth += 1
            elif math[k] == "}":
                brace_depth -= 1
                if brace_depth < 0:
                    errors.append(f"{md}:{lineno}: 数学公式存在多余右花括号 }}")
                    break
            k += 1
        if brace_depth > 0:
            errors.append(f"{md}:{lineno}: 数学公式存在 {brace_depth} 个未闭合左花括号 {{")

        # 3. 检查 \left / \right 配对（排除 \leftarrow 等字母后缀宏）
        lr_depth = 0
        for m in lr_re.finditer(math):
            lr_depth += 1 if m.group(1) == "left" else -1
            if lr_depth < 0:
                errors.append(f"{md}:{lineno}: 数学公式存在多余 \\right")
                break
        if lr_depth > 0:
            errors.append(f"{md}:{lineno}: 数学公式存在 {lr_depth} 个未闭合 \\left")

        # 4. 检查 \begin{env} / \end{env} 栈配对
        env_stack: list[str] = []
        for m in env_re.finditer(math):
            kind, name = m.group(1), m.group(2)
            if kind == "begin":
                env_stack.append(name)
            else:
                if not env_stack or env_stack[-1] != name:
                    errors.append(f"{md}:{lineno}: 数学环境 \\end{{{name}}} 未与 \\begin 配对")
                    break
                env_stack.pop()
        if env_stack:
            errors.append(f"{md}:{lineno}: 数学环境 \\begin{{{env_stack[-1]}}} 未闭合")

    return errors


def validate_progress_yaml() -> list[str]:
    if not PROGRESS_FILE.exists():
        return []
    errors: list[str] = []
    try:
        data = yaml.safe_load(PROGRESS_FILE.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        return [f"{PROGRESS_FILE}: YAML 解析失败: {exc}"]

    if data is None:
        return []
    if not isinstance(data, dict):
        return [f"{PROGRESS_FILE}: 必须为路径到属性字典的映射"]

    for rel_path, meta in data.items():
        target = (DOCS_DIR / str(rel_path)).resolve()
        if not target.exists():
            errors.append(f"{PROGRESS_FILE}: 路径不存在 -> {rel_path}")
        if not isinstance(meta, dict):
            errors.append(f"{PROGRESS_FILE}: {rel_path} 的值必须为字典")
            continue
        if "type" in meta and meta["type"] not in VALID_TYPES:
            errors.append(f"{PROGRESS_FILE}: {rel_path} 无效 type={meta['type']!r}")
        if "mastery" in meta and meta["mastery"] not in VALID_MASTERY:
            errors.append(f"{PROGRESS_FILE}: {rel_path} 无效 mastery={meta['mastery']!r}")
        if "verified" in meta:
            verified = meta["verified"]
            if not isinstance(verified, list) or any(v not in VALID_VERIFIED for v in verified):
                errors.append(
                    f"{PROGRESS_FILE}: {rel_path} verified 必须为 {sorted(VALID_VERIFIED)} 的列表"
                )
    return errors


def check_file(md: Path) -> list[str]:
    errors: list[str] = []
    text = md.read_text(encoding="utf-8")
    clean_lines = strip_code(text)
    errors.extend(check_wide_display_math(md, clean_lines))
    errors.extend(check_ordered_list_math_breaks(md, clean_lines))
    errors.extend(check_katex_syntax(md, clean_lines))

    for lineno, line in clean_lines:
        for token in has_forbidden_math_delimiter(line):
            errors.append(f"{md}:{lineno}: 检测到禁止的数学定界符 {token}")

        if ANCHOR_RE.search(line):
            errors.append(f"{md}:{lineno}: 检测到禁止的手写 HTML 锚点 <a id=...>")

        for m in LINK_RE.finditer(line):
            raw_target = m.group(1).strip().split()[0]
            if (
                not raw_target
                or raw_target.startswith(("http://", "https://", "mailto:", "#"))
            ):
                continue
            path_part = raw_target.split("#", 1)[0].split("?", 1)[0]
            if not path_part:
                continue
            decoded = urllib.parse.unquote(path_part)
            resolved = (md.parent / decoded).resolve()
            if not resolved.exists():
                errors.append(f"{md}:{lineno}: 断链 -> {raw_target}")

    return errors


def main() -> int:
    md_files = sorted(DOCS_DIR.rglob("*.md"))
    all_errors: list[str] = []
    all_errors.extend(validate_progress_yaml())
    for md in md_files:
        all_errors.extend(check_file(md))

    if all_errors:
        print("[校验失败] 发现以下问题：", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(f"[校验通过] 共检查 {len(md_files)} 个 Markdown 文件，0 断链，0 语法违规。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
