import pathlib

root = pathlib.Path(r"docs/07_机器人学习与强化学习")
for p in sorted(root.rglob("*.md")):
    if p.name == "index.md":
        continue
    print("===", p.relative_to(root).as_posix(), "===")
    lines = p.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines, 1):
        if line.startswith("## ") or "痛点" in line or "上帝视角" in line or ".svg" in line:
            print(f"  L{i}: {line}")
