import os
import pathlib
import re
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
root = pathlib.Path(__file__).resolve().parents[2]
venv_py = root / ".venv" / "Scripts" / "python.exe"
py = str(venv_py if venv_py.exists() else pathlib.Path(sys.executable))
audit = root / ".agents" / "skills" / "robotics-docs" / "scripts" / "audit_kb_doc.py"
env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def find_npm_cmd() -> list[str]:
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if npm:
        return [npm, "run", "build"]
    portable_dir = root / ".node" / "node-v22.24.0-win-x64"
    portable_npm = portable_dir / ("npm.cmd" if os.name == "nt" else "npm")
    if portable_npm.exists():
        env["PATH"] = f"{portable_dir}{os.pathsep}{env.get('PATH', '')}"
        return [str(portable_npm), "run", "build"]
    return ["npm", "run", "build"]


def collect_referenced_svgs(md_files: list[pathlib.Path]) -> list[str]:
    names: set[str] = set()
    for md in md_files:
        text = md.read_text(encoding="utf-8")
        names.update(re.findall(r"assets/figures/([^)\"'\s]+\.svg)", text))
    return sorted(str(root / "docs" / "assets" / "figures" / name) for name in names)


def run_step(name, cmd, filter_ch07=False):
    print(f"\n=== {name} ===", flush=True)
    p = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if filter_ch07:
        lines = (p.stdout + "\n" + p.stderr).splitlines()
        ch07_lines = [l for l in lines if "07_机器人学习与强化学习" in l]
        other_lines = [l for l in lines if l.strip().startswith("- ") and "07_机器人学习与强化学习" not in l]
        print(f"Ch07 issues: {len(ch07_lines)}, Other chapters pre-existing issues: {len(other_lines)}")
        for l in ch07_lines:
            print(l)
    else:
        if p.stdout.strip():
            print(p.stdout.strip())
        if p.stderr.strip():
            for l in p.stderr.splitlines():
                if "build complete" in l or "ERROR" in l or "WARNING" in l or "error" in l or "失败" in l or "问题" in l or l.strip().startswith("- "):
                    print("STDERR:", l)
    print(f"EXIT={p.returncode}", flush=True)
    return p.returncode


def run_batched_audit(label: str, flag: str, extra_args: list[str], files: list[str], batch_size: int = 50) -> int:
    for idx in range(0, len(files), batch_size):
        chunk = files[idx : idx + batch_size]
        part = f" (batch {idx // batch_size + 1})" if len(files) > batch_size else ""
        rc = run_step(f"{label}{part} ({len(chunk)} files)", [py, str(audit), *extra_args, flag, *chunk])
        if rc != 0:
            return rc
    return 0


codes = {}
codes["pytest"] = run_step("Gate 1: pytest", [py, "-m", "pytest", "-p", "no:cacheprovider", "-q"])
codes["update_progress"] = run_step("Gate 2: update_progress", [py, "scripts/update_progress.py"])
codes["check_links"] = run_step("Gate 3: check_links", [py, "scripts/check_links.py"])
codes["vitepress_build"] = run_step("Gate 4: vitepress build", find_npm_cmd())

if audit.exists():
    md_paths = sorted((root / "docs" / "07_机器人学习与强化学习").rglob("*.md"))
    md_files = [str(p) for p in md_paths]
    codes["audit_md"] = run_batched_audit("Gate 5a: audit_kb_doc MD", "--md", ["--skip-bridge"], md_files)

    svg_files = collect_referenced_svgs(md_paths)
    codes["audit_svg"] = run_batched_audit("Gate 5b: audit_kb_doc SVG", "--svg", ["--min-font", "11.5"], svg_files)

    html_files = sorted(str(p) for p in (root / "docs" / ".vitepress" / "dist" / "07_机器人学习与强化学习").rglob("*.html"))
    codes["audit_html"] = run_batched_audit("Gate 5c: audit_kb_doc HTML", "--html", [], html_files)
else:
    print("\n=== Gate 5: audit_kb_doc skipped (script not found) ===", flush=True)

print("\nSUMMARY:", codes, flush=True)
if any(rc != 0 for rc in codes.values()):
    sys.exit(1)
