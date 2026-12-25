import glob
import os
import pathlib
import shutil
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
root = pathlib.Path(__file__).resolve().parents[2]
venv_py = root / ".venv" / "Scripts" / "python.exe"
py = str(venv_py if venv_py.exists() else pathlib.Path(sys.executable))
audit = root / ".agents" / "skills" / "robotics-kb-authoring" / "scripts" / "audit_kb_doc.py"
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
                if "build complete" in l or "ERROR" in l or "WARNING" in l or "error" in l:
                    print("STDERR:", l)
    print(f"EXIT={p.returncode}", flush=True)
    return p.returncode


run_step("Gate 1: pytest", [py, "-m", "pytest", "-q"])
run_step("Gate 2: update_progress", [py, "scripts/update_progress.py"])
run_step("Gate 3: check_links (Ch07 filter)", [py, "scripts/check_links.py"], filter_ch07=True)
run_step("Gate 4: vitepress build", find_npm_cmd())

if audit.exists():
    md_files = sorted(str(p) for p in (root / "docs" / "07_机器人学习与强化学习").rglob("*.md"))
    run_step(f"Gate 5a: audit_kb_doc MD ({len(md_files)} files)", [py, str(audit), "--md"] + md_files)

    svg_files = sorted(glob.glob(str(root / "docs" / "assets" / "figures" / "rl07_*.svg")))
    run_step(f"Gate 5b: audit_kb_doc SVG ({len(svg_files)} files)", [py, str(audit), "--svg"] + svg_files)

    html_files = sorted(str(p) for p in (root / "docs" / ".vitepress" / "dist" / "07_机器人学习与强化学习").rglob("*.html"))
    run_step(f"Gate 5c: audit_kb_doc HTML ({len(html_files)} files)", [py, str(audit), "--html"] + html_files)
else:
    print("\n=== Gate 5: audit_kb_doc skipped (script not found) ===", flush=True)
