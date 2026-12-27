import os
import pathlib
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
VENV_PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
PY = VENV_PY if os.path.exists(VENV_PY) else sys.executable
AUDIT = os.path.join(ROOT, ".agents", "skills", "robotics-docs", "scripts", "audit_kb_doc.py")

MD_FILES = [
    os.path.join("docs", "08_机器人工程与系统实现", "1.执行器与电机控制", "电机建模与摩擦辨识.md"),
    os.path.join("docs", "08_机器人工程与系统实现", "2.嵌入式与实时系统", "多频率控制环与异步实时架构.md"),
    os.path.join("docs", "08_机器人工程与系统实现", "3.机器人软件架构", "ROS2与OCS2接口及工程排障规范.md"),
    os.path.join("docs", "08_机器人工程与系统实现", "4.仿真平台与跨引擎验证", "Pinocchio与MuJoCo与IsaacLab跨引擎对齐.md"),
]

HTML_FILES = [
    os.path.join("docs", ".vitepress", "dist", "08_机器人工程与系统实现", "1.执行器与电机控制", "电机建模与摩擦辨识.html"),
    os.path.join("docs", ".vitepress", "dist", "08_机器人工程与系统实现", "2.嵌入式与实时系统", "多频率控制环与异步实时架构.html"),
    os.path.join("docs", ".vitepress", "dist", "08_机器人工程与系统实现", "3.机器人软件架构", "ROS2与OCS2接口及工程排障规范.html"),
    os.path.join("docs", ".vitepress", "dist", "08_机器人工程与系统实现", "4.仿真平台与跨引擎验证", "Pinocchio与MuJoCo与IsaacLab跨引擎对齐.html"),
]


def collect_ch08_svgs() -> list[str]:
    names: set[str] = set()
    for md_rel in MD_FILES:
        text = pathlib.Path(ROOT, md_rel).read_text(encoding="utf-8")
        names.update(re.findall(r"assets/figures/([^)\"'\s]+\.svg)", text))
    return sorted(os.path.join("docs", "assets", "figures", name) for name in names)


def find_npm_build(env):
    npm = shutil.which("npm.cmd") or shutil.which("npm")
    if npm:
        return [npm, "run", "build"]
    portable_dir = os.path.join(ROOT, ".node", "node-v22.24.0-win-x64")
    portable_npm = os.path.join(portable_dir, "npm.cmd" if os.name == "nt" else "npm")
    if os.path.exists(portable_npm):
        env["PATH"] = f"{portable_dir}{os.pathsep}{env.get('PATH', '')}"
        return [portable_npm, "run", "build"]
    return ["npm", "run", "build"]


def run_step(name, cmd, env=None):
    run_env = env if env is not None else os.environ.copy()
    run_env["PYTHONUTF8"] = "1"
    run_env["PYTHONIOENCODING"] = "utf-8"
    print(f"=== {name} ===")
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=run_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.stdout.strip():
        print(proc.stdout.strip())
    if proc.stderr.strip():
        print("[STDERR]", proc.stderr.strip())
    print(f"[EXIT] {name}: {proc.returncode}\n")
    return proc.returncode


def main():
    codes = {}
    codes["pytest"] = run_step("1. pytest", [PY, "-m", "pytest", "-p", "no:cacheprovider", "-q"])
    codes["update_progress"] = run_step("2. update_progress", [PY, os.path.join("scripts", "update_progress.py")])
    codes["check_links"] = run_step("3. check_links", [PY, os.path.join("scripts", "check_links.py")])

    build_env = os.environ.copy()
    codes["vitepress_build"] = run_step("4. vitepress build", find_npm_build(build_env), env=build_env)

    svgs_rel = collect_ch08_svgs()
    print(f"Found {len(svgs_rel)} active Ch08 SVGs")

    if os.path.exists(AUDIT):
        audit_cmd = [
            PY,
            AUDIT,
            "--skip-bridge",
            "--min-font",
            "11.5",
            "--md",
            *MD_FILES,
            "--svg",
            *svgs_rel,
            "--html",
            *HTML_FILES,
        ]
        codes["audit"] = run_step("5. audit_kb_doc (md + svg + html)", audit_cmd)
    else:
        print("=== 5. audit_kb_doc skipped (script not found) ===")

    print("SUMMARY:", codes)
    if any(v != 0 for v in codes.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
