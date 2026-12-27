#!/usr/bin/env python3
"""从 docs/ 专题的 H1 标题、docs/.vitepress/config.mts 侧边栏顺序与根目录 progress.yaml 自动生成全库与各体系首页的学习进度表。"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = ROOT / "docs"
VITEPRESS_CONFIG_FILE = DOCS_DIR / ".vitepress" / "config.mts"
PROGRESS_FILE = ROOT / "progress.yaml"
START_MARKER = "<!-- PROGRESS:START -->"
END_MARKER = "<!-- PROGRESS:END -->"

DOMAIN_TITLES = {
    "01_数学基础": "一、数学基础",
    "02_运动学与动力学": "二、运动学与动力学",
    "03_数值优化与求解器": "三、数值优化与求解器",
    "04_感知与状态估计": "四、感知与状态估计",
    "05_控制理论与算法": "五、控制理论与算法",
    "06_运动规划与轨迹生成": "六、运动规划与轨迹生成",
    "07_机器人学习与强化学习": "七、机器人学习与强化学习",
    "08_机器人工程与系统实现": "八、机器人工程与系统实现",
    "09_个人项目集合": "九、个人项目与研究前沿",
}

TYPE_LABELS = {
    "theory": "理论",
    "algo": "算法",
    "eng": "工程",
    "paper": "论文",
    "project": "项目",
}

FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")


def load_nav_order() -> dict[str, int]:
    """解析 docs/.vitepress/config.mts 中的 sidebar link 顺序，返回各专题相对 docs/ 路径的索引。"""
    if not VITEPRESS_CONFIG_FILE.exists():
        return {}
    text = VITEPRESS_CONFIG_FILE.read_text(encoding="utf-8")
    sidebar_idx = text.find("sidebar:")
    search_text = text[sidebar_idx:] if sidebar_idx != -1 else text
    order: dict[str, int] = {}

    for match in re.finditer(r"link:\s*['\"](/[^'\"]+)['\"]", search_text):
        raw_link = match.group(1)
        if raw_link in {"/", "/progress"} or raw_link.endswith("/"):
            continue
        rel = raw_link.lstrip("/")
        if not rel.endswith(".md"):
            rel = f"{rel}.md"
        if rel not in order:
            order[rel] = len(order)
    return order


def load_progress_meta() -> dict[str, dict]:
    if not PROGRESS_FILE.exists():
        return {}
    data = yaml.safe_load(PROGRESS_FILE.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"{PROGRESS_FILE} 必须为路径到属性字典的映射")
    return {Path(k).as_posix(): (v if isinstance(v, dict) else {}) for k, v in data.items()}


def extract_h1_title(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines():
        if not in_fence:
            m_fence = FENCE_RE.match(line)
            if m_fence:
                in_fence = True
                fence_char = m_fence.group(1)[0]
                fence_len = len(m_fence.group(1))
                continue
            m_h1 = re.match(r"^#\s+(.+?)\s*$", line)
            if m_h1:
                return m_h1.group(1)
        else:
            if re.match(rf"^[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*$", line):
                in_fence = False
    return path.stem


def format_verified(verified: object) -> str:
    if not verified:
        return "—"
    if isinstance(verified, list):
        return ", ".join(f"`{v}`" for v in verified)
    return f"`{verified}`"


def replace_progress_block(index_path: Path, body: str) -> bool:
    text = index_path.read_text(encoding="utf-8")
    if START_MARKER not in text or END_MARKER not in text:
        print(f"[WARN] 缺少进度标记，跳过: {index_path}", file=sys.stderr)
        return False
    pattern = re.compile(
        rf"{re.escape(START_MARKER)}.*?{re.escape(END_MARKER)}",
        re.DOTALL,
    )
    new_block = f"{START_MARKER}\n{body}\n{END_MARKER}"
    updated = pattern.sub(new_block, text, count=1)
    if updated != text:
        index_path.write_text(updated, encoding="utf-8")
        return True
    return False


def collect_domain_notes(
    domain_dir: Path,
    progress_meta: dict[str, dict],
    nav_order: dict[str, int],
) -> list[tuple[Path, dict]]:
    notes: list[tuple[Path, dict]] = []
    for md in sorted(domain_dir.rglob("*.md")):
        if md.name == "index.md":
            continue
        rel_docs = md.relative_to(DOCS_DIR).as_posix()
        meta = dict(progress_meta.get(rel_docs, {}))
        meta["title"] = extract_h1_title(md)
        meta["_order"] = nav_order.get(rel_docs, 10**9)
        notes.append((md, meta))
    notes.sort(key=lambda item: (item[1]["_order"], item[0].relative_to(DOCS_DIR).as_posix()))
    return notes


def build_domain_table(domain_dir: Path, notes: list[tuple[Path, dict]]) -> str:
    if not notes:
        return "_本体系暂无已迁移专题，请参照迁移清单逐步填充。_"

    lines = [
        "| 分目录 / 模块 | 专题 | 类型 | 掌握等级 | 已验证维度 | 最近更新 |",
        "|---|---|---|---|---|---|",
    ]
    for md, meta in notes:
        rel = Path(os.path.relpath(md, domain_dir)).as_posix()
        sub = md.parent.name if md.parent != domain_dir else "总览/研究资产"
        title = meta["title"]
        raw_type = meta.get("type", "")
        ntype = TYPE_LABELS.get(str(raw_type), str(raw_type)) if raw_type else "—"
        mastery = f"`{meta.get('mastery', 'L0')}`"
        verified = format_verified(meta.get("verified"))
        updated = str(meta.get("updated", "—"))
        lines.append(f"| {sub} | [{title}]({rel}) | {ntype} | {mastery} | {verified} | {updated} |")
    return "\n".join(lines)


def _format_mastery_counts(items: list[dict]) -> str:
    counts: dict[str, int] = {f"L{i}": 0 for i in range(6)}
    for meta in items:
        m = str(meta.get("mastery", "L0"))
        counts[m] = counts.get(m, 0) + 1
    return " · ".join(f"`{k}`: {v}" for k, v in counts.items() if v > 0)


def build_root_summary_table(
    domain_groups: list[tuple[str, list[tuple[Path, dict]]]],
    total_notes: int,
    all_metas: list[dict],
) -> str:
    if total_notes == 0:
        return "_暂无已收录专题。_"

    summary = _format_mastery_counts(all_metas)
    lines = [
        f"当前累计已收录 **{total_notes}** 篇专题（{summary}）。",
        "",
        "| 知识体系 | 专题数 | 掌握等级分布 | 入口 |",
        "|---|---|---|---|",
    ]
    for domain_key, notes in domain_groups:
        domain_label = DOMAIN_TITLES.get(domain_key, domain_key)
        dist = _format_mastery_counts([meta for _, meta in notes]) or "—"
        lines.append(
            f"| {domain_label} | {len(notes)} | {dist} | [进入本章]({domain_key}/index.md) |"
        )
    return "\n".join(lines)


def build_full_progress_table(all_notes: list[tuple[str, Path, dict]]) -> str:
    if not all_notes:
        return "_暂无已收录专题。_"

    summary = _format_mastery_counts([meta for _, _, meta in all_notes])
    lines = [
        f"当前累计已收录 **{len(all_notes)}** 篇专题（{summary}）。",
        "",
        "| 所属体系 | 专题 | 类型 | 掌握等级 | 已验证维度 | 最近更新 |",
        "|---|---|---|---|---|---|",
    ]
    for domain_key, md, meta in all_notes:
        rel = Path(os.path.relpath(md, DOCS_DIR)).as_posix()
        domain_label = DOMAIN_TITLES.get(domain_key, domain_key)
        title = meta["title"]
        raw_type = meta.get("type", "")
        ntype = TYPE_LABELS.get(str(raw_type), str(raw_type)) if raw_type else "—"
        mastery = f"`{meta.get('mastery', 'L0')}`"
        verified = format_verified(meta.get("verified"))
        updated = str(meta.get("updated", "—"))
        lines.append(
            f"| {domain_label} | [{title}]({rel}) | {ntype} | {mastery} | {verified} | {updated} |"
        )
    return "\n".join(lines)


def main() -> int:
    progress_meta = load_progress_meta()
    nav_order = load_nav_order()
    all_notes: list[tuple[str, Path, dict]] = []
    domain_groups: list[tuple[str, list[tuple[Path, dict]]]] = []
    updated_count = 0

    for domain_dir in sorted(DOCS_DIR.glob("[0-9][0-9]_*")):
        if not domain_dir.is_dir():
            continue
        notes = collect_domain_notes(domain_dir, progress_meta, nav_order)
        domain_groups.append((domain_dir.name, notes))
        for md, meta in notes:
            all_notes.append((domain_dir.name, md, meta))

        index_file = domain_dir / "index.md"
        if index_file.exists():
            table = build_domain_table(domain_dir, notes)
            if replace_progress_block(index_file, table):
                updated_count += 1

    root_index = DOCS_DIR / "index.md"
    if root_index.exists():
        summary_table = build_root_summary_table(
            domain_groups,
            len(all_notes),
            [meta for _, _, meta in all_notes],
        )
        if replace_progress_block(root_index, summary_table):
            updated_count += 1

    progress_page = DOCS_DIR / "progress.md"
    if progress_page.exists():
        full_table = build_full_progress_table(all_notes)
        if replace_progress_block(progress_page, full_table):
            updated_count += 1

    print(f"[进度表同步完成] 共统计 {len(all_notes)} 篇专题，更新 {updated_count} 个索引页。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
