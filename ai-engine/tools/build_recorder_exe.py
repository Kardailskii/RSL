"""Сборка переносимого рекордера: PyInstaller -> dist/RSLRecorder -> zip."""

import os
import shutil
import subprocess
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "rsl2", "recorder_app.py")
OUT = os.path.join(ROOT, "dist", "RSLRecorder")
BUILD = os.path.join(ROOT, "build", "recorder_dist")


def run(cmd):
    print(" ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def main():
    py = sys.executable
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        run([py, "-m", "pip", "install", "pyinstaller"])
    shutil.rmtree(BUILD, ignore_errors=True)
    os.makedirs(BUILD, exist_ok=True)
    run([py, "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
         "--name", "RSLRecorder", "--distpath", BUILD, "--workpath",
         os.path.join(ROOT, "build", "recorder_obj"),
         "--specpath", os.path.join(ROOT, "build"), APP])
    built = os.path.join(BUILD, "RSLRecorder")
    if not os.path.isdir(built):
        raise SystemExit("PyInstaller не создал папку")
    os.makedirs(OUT, exist_ok=True)
    for name in os.listdir(built):
        src = os.path.join(built, name)
        dst = os.path.join(OUT, name)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
    readme = os.path.join(ROOT, "tools", "recorder_README.txt")
    if os.path.exists(readme):
        shutil.copy2(readme, os.path.join(OUT, "README.txt"))
    zpath = os.path.join(ROOT, "dist", "RSLRecorder.zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, files in os.walk(OUT):
            if "sessions" in dirs:
                dirs.remove("sessions")
            for fn in files:
                if fn.lower().endswith(".zip"):
                    continue
                p = os.path.join(root, fn)
                z.write(p, os.path.join("RSLRecorder", os.path.relpath(p, OUT)))
    print("готово:", zpath, round(os.path.getsize(zpath) / 1e6, 1), "МБ")


if __name__ == "__main__":
    main()
