#!/usr/bin/env python3
"""将 Markdown 中的 \\[...\\] / \\(...\\) 数学定界符与 <a id="..."></a> 锚点转换为标准格式。

用法:
  python scripts/convert_math.py --check <file_or_dir>...
  python scripts/convert_math.py --write <file_or_dir>...
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ANCHOR_RE = re.compile(r'<a\s+id=["\'][^"\']+["\']\s*>\s*</a>\s*\n?', re.IGNORECASE)
FENCE_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")


@dataclass
class Stats:
    block_count: int = 0
    inline_count: int = 0
    anchor_count: int = 0


def _split_code_spans(line: str) -> list[tuple[bool, str]]:
    """把单行拆分为 (is_code, text) 片段，跳过行内反引号代码。"""
    parts: list[tuple[bool, str]] = []
    i = 0
    n = len(line)
    buf: list[str] = []

    while i < n:
        if line[i] == "`":
            ticks = 0
            j = i
            while j < n and line[j] == "`":
                ticks += 1
                j += 1
            close_idx = line.find("`" * ticks, j)
            if close_idx != -1:
                if buf:
                    parts.append((False, "".join(buf)))
                    buf.clear()
                end = close_idx + ticks
                parts.append((True, line[i:end]))
                i = end
                continue
        buf.append(line[i])
        i += 1

    if buf:
        parts.append((False, "".join(buf)))
    return parts


def _mask_fences_and_inline_code(text: str) -> tuple[str, list[str]]:
    """用占位符保护围栏代码块和行内代码，避免转换代码内的符号。"""
    placeholders: list[str] = []
    lines = text.splitlines(keepends=True)
    out_lines: list[str] = []

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_buf: list[str] = []

    def add_placeholder(content: str) -> str:
        idx = len(placeholders)
        placeholders.append(content)
        return f"\x00CODEPH{idx}\x00"

    for line in lines:
        stripped = line.rstrip("\r\n")
        if not in_fence:
            m = FENCE_RE.match(stripped)
            if m:
                in_fence = True
                fence_char = m.group(2)[0]
                fence_len = len(m.group(2))
                fence_buf = [line]
                continue
            parts = _split_code_spans(line)
            rebuilt = []
            for is_code, seg in parts:
                rebuilt.append(add_placeholder(seg) if is_code else seg)
            out_lines.append("".join(rebuilt))
        else:
            fence_buf.append(line)
            if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", stripped):
                out_lines.append(add_placeholder("".join(fence_buf)))
                fence_buf = []
                in_fence = False

    if fence_buf:
        out_lines.append(add_placeholder("".join(fence_buf)))

    return "".join(out_lines), placeholders


def _restore_placeholders(text: str, placeholders: list[str]) -> str:
    return re.sub(r"\x00CODEPH(\d+)\x00", lambda m: placeholders[int(m.group(1))], text)


def _find_unescaped(text: str, target: str, start: int) -> int:
    """查找目标双字符定界符，严格跳过 '\\\\' 转义序列（如 \\\\[6pt]）。"""
    i = start
    n = len(text)
    while i < n - 1:
        if text[i : i + 2] == "\\\\":
            i += 2
            continue
        if text[i : i + len(target)] == target:
            return i
        i += 1
    return -1


def process_text(text: str) -> tuple[str, Stats]:
    masked, placeholders = _mask_fences_and_inline_code(text)
    stats = Stats()

    # 1. 移除旧 HTML 手写锚点
    masked, anchor_n = ANCHOR_RE.subn("", masked)
    stats.anchor_count = anchor_n

    # 2. 顺序扫描转换 \[...\] 与 \(...\)
    out: list[str] = []
    i = 0
    n = len(masked)
    while i < n:
        if i + 1 < n and masked[i : i + 2] == "\\\\":
            out.append("\\\\")
            i += 2
            continue
        if i + 1 < n and masked[i : i + 2] == "\\[":
            end = _find_unescaped(masked, "\\]", i + 2)
            if end != -1:
                inner = masked[i + 2 : end].strip("\r\n ")
                stats.block_count += 1
                prev = "".join(out)
                prefix = ""
                if prev and not prev.endswith("\n\n"):
                    prefix = "\n" if prev.endswith("\n") else "\n\n"
                suffix = "\n\n"
                if end + 2 < n and masked[end + 2] == "\n":
                    if end + 3 < n and masked[end + 3] == "\n":
                        suffix = ""
                    else:
                        suffix = "\n"
                out.append(f"{prefix}$$\n{inner}\n$${suffix}")
                i = end + 2
                continue
        if i + 1 < n and masked[i : i + 2] == "\\(":
            end = _find_unescaped(masked, "\\)", i + 2)
            if end != -1:
                inner = masked[i + 2 : end].strip()
                stats.inline_count += 1
                out.append(f"${inner}$")
                i = end + 2
                continue
        out.append(masked[i])
        i += 1

    converted = _restore_placeholders("".join(out), placeholders)
    return converted, stats


def collect_files(targets: list[str]) -> list[Path]:
    files: list[Path] = []
    for t in targets:
        p = Path(t)
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.md")))
        else:
            print(f"[ERROR] 路径不存在: {t}", file=sys.stderr)
            sys.exit(2)
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description="检查或转换 Markdown 公式定界符与旧锚点")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="仅统计并报告待转换项，不修改文件")
    mode.add_argument("--write", action="store_true", help="原地转换并保存文件")
    parser.add_argument("paths", nargs="+", help="待处理的文件或目录路径")
    args = parser.parse_args()

    files = collect_files(args.paths)
    total = Stats()
    changed_files = 0

    for f in files:
        original = f.read_text(encoding="utf-8")
        converted, stats = process_text(original)
        total.block_count += stats.block_count
        total.inline_count += stats.inline_count
        total.anchor_count += stats.anchor_count

        if stats.block_count or stats.inline_count or stats.anchor_count:
            changed_files += 1
            print(
                f"{f}: block(\\[\\])={stats.block_count}, "
                f"inline(\\(\\))={stats.inline_count}, anchors={stats.anchor_count}"
            )
            if args.write and converted != original:
                f.write_text(converted, encoding="utf-8")

    action = "写入修改" if args.write else "只读扫描"
    print(
        f"[{action}完成] 文件数={len(files)}, 涉及文件={changed_files}, "
        f"合计 block={total.block_count}, inline={total.inline_count}, anchors={total.anchor_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
