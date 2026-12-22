"""Voice Prompter 2.0 一键自检、构建 64/32 位语音宿主并打包 NVDA 附加组件。"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist"
BUILD = ROOT / ".build"
ADDON_DIR = ROOT / "addon"
SIDECAR_DIR = ROOT / "sidecar"
VOICE_HOST_SRC = ROOT / "voiceHost" / "host.py"

HOST64_NAME = "VoicePrompterVoiceHost.exe"
HOST32_NAME = "VoicePrompterVoiceHost32.exe"
ADDON_FILENAME = "VoicePrompter-0.1.0.nvda-addon"
SOURCE_ZIP_NAME = "VoicePrompter-0.1.0-source.zip"

PYTHON32_CANDIDATES = (
    Path(os.environ.get("LOCALAPPDATA", "")) / "VoicePrompterBuild" / "python32" / "python.exe",
    Path(r"C:\Python313-32\python.exe"),
    Path(r"C:\Python312-32\python.exe"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _find_python32() -> Path | None:
    env = os.environ.get("VOICE_PROMPTER_PYTHON32", "").strip()
    if env and Path(env).is_file():
        return Path(env)
    for cand in PYTHON32_CANDIDATES:
        if cand.is_file():
            return cand
    return None


def _build_voice_host(python_exe: Path, name: str, out_dir: Path, rebuild: bool) -> Path:
    """使用 PyInstaller --onedir 构建零解压冷启动语音宿主（比 --onefile 启动快约 10 倍）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(name).stem
    bundle_dir = out_dir / stem
    exe_path = bundle_dir / name
    stamp_path = out_dir / (name + ".onedir.sha256")
    current_hash = _sha256(VOICE_HOST_SRC)
    if not rebuild and exe_path.is_file() and stamp_path.is_file() and stamp_path.read_text(encoding="utf-8").strip() == current_hash:
        print(f"复用未变更的语音宿主目录：{bundle_dir}")
        return bundle_dir

    shutil.rmtree(bundle_dir, ignore_errors=True)
    work_dir = BUILD / f"pyinstaller-{name}"
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(python_exe), "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--console",
        "--name", stem,
        "--distpath", str(out_dir),
        "--workpath", str(work_dir / "work"),
        "--specpath", str(work_dir / "spec"),
        "--hidden-import", "ctypes.wintypes",
        "--hidden-import", "winsound",
        "--hidden-import", "unicodedata",
        str(VOICE_HOST_SRC),
    ]
    print(f"正在构建高速目录版语音宿主 {name}（使用 {python_exe}）…")
    subprocess.run(cmd, check=True)
    if not exe_path.is_file():
        raise FileNotFoundError(f"PyInstaller 未生成预期的宿主文件：{exe_path}")
    stamp_path.write_text(current_hash, encoding="utf-8")
    return bundle_dir


def _copy_tree_clean(src: Path, dst: Path) -> None:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", "*.tmp", ".DS_Store")
    shutil.copytree(src, dst, ignore=ignore, dirs_exist_ok=True)


def _zip_directory(directory: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive_path.with_suffix(archive_path.suffix + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file in sorted(directory.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(directory).as_posix())
    os.replace(tmp, archive_path)


def main() -> int:
    parser = argparse.ArgumentParser(description="构建 Voice Prompter 0.1.0 附加组件")
    parser.add_argument("--rebuild-voice-host", action="store_true", help="强制重建 64/32 位语音宿主")
    parser.add_argument("--skip-selfcheck", action="store_true", help="跳过自检")
    args = parser.parse_args()

    if not args.skip_selfcheck:
        subprocess.run([sys.executable, str(ROOT / "tests" / "selfcheck.py")], check=True)

    host64_dir = BUILD / "voiceHost64"
    host32_dir = BUILD / "voiceHost32"
    host64 = _build_voice_host(Path(sys.executable), HOST64_NAME, host64_dir, args.rebuild_voice_host)
    py32 = _find_python32()
    host32 = _build_voice_host(py32, HOST32_NAME, host32_dir, args.rebuild_voice_host) if py32 else None
    if host32 is None:
        print("警告：未找到 32 位 Python，本次跳过 32 位 SAPI4 宿主打包。")

    # 1. 组装 .nvda-addon 包
    staging = BUILD / "addon-staging"
    shutil.rmtree(staging, ignore_errors=True)
    _copy_tree_clean(ADDON_DIR, staging)
    _copy_tree_clean(SIDECAR_DIR, staging / "sidecar")
    _copy_tree_clean(host64, staging / "voiceHost" / host64.name)
    if host32 is not None:
        _copy_tree_clean(host32, staging / "voiceHost32" / host32.name)

    addon_out = DIST / ADDON_FILENAME
    _zip_directory(staging, addon_out)
    print(f"构建完成：{addon_out}（{addon_out.stat().st_size / (1024 * 1024):.2f} MiB）")

    # 2. 组装完整源码包
    src_staging = BUILD / "source-staging"
    shutil.rmtree(src_staging, ignore_errors=True)
    src_staging.mkdir(parents=True, exist_ok=True)
    for folder in ("addon", "sidecar", "voiceHost", "tests"):
        _copy_tree_clean(ROOT / folder, src_staging / folder)
    for top_file in ("README.md", "build.py"):
        if (ROOT / top_file).is_file():
            shutil.copy2(ROOT / top_file, src_staging / top_file)
    src_zip = DIST / SOURCE_ZIP_NAME
    _zip_directory(src_staging, src_zip)
    print(f"构建完成：{src_zip}（{src_zip.stat().st_size / (1024 * 1024):.2f} MiB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
