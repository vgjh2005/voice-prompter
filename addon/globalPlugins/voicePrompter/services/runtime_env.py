"""识别 Sidecar 运行环境自动探测（兼容冻结 exe 与源码 + 64 位 Python 环境）。"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class BinaryCheck:
    path: str = ""
    valid: bool = False
    version: str = ""
    bits: int = 0
    core_supported: bool = False
    full_supported: bool = False
    error: str = ""


@dataclass(frozen=True)
class SidecarTarget:
    path: str = ""
    mode: str = ""        # "frozen" | "source"
    valid: bool = False
    error: str = ""


@dataclass(frozen=True)
class RuntimeSelection:
    mode: str = ""
    sidecar: SidecarTarget = field(default_factory=SidecarTarget)
    python: BinaryCheck = field(default_factory=BinaryCheck)
    script_runtime_manager: str = ""
    problems: tuple[str, ...] = ()

    @property
    def ready(self) -> bool:
        if not self.sidecar.valid:
            return False
        if self.mode == "frozen":
            return True
        return self.python.valid and self.python.core_supported


def _probe_python(executable: str) -> BinaryCheck:
    if not executable or not os.path.isfile(executable):
        return BinaryCheck(path=executable, valid=False, error="找不到 Python 解释器")
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        completed = subprocess.run(
            [
                executable, "-c",
                "import struct, sys; print(f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}|{struct.calcsize(\"P\")*8}')",
            ],
            capture_output=True, text=True, timeout=6, creationflags=creationflags,
        )
    except Exception as error:
        return BinaryCheck(path=executable, valid=False, error=f"检测 Python 失败：{error}")
    if completed.returncode != 0:
        return BinaryCheck(path=executable, valid=False, error="Python 解释器无法正常启动")
    parts = completed.stdout.strip().split("|")
    if len(parts) != 2:
        return BinaryCheck(path=executable, valid=False, error="无法解析 Python 版本")
    ver, bits_str = parts
    try:
        major, minor = (int(x) for x in ver.split(".")[:2])
        bits = int(bits_str)
    except ValueError:
        return BinaryCheck(path=executable, valid=False, error="Python 版本格式无效")
    core_ok = bits == 64 and (major, minor) >= (3, 10)
    full_ok = bits == 64 and (major, minor) >= (3, 12)
    err = "" if core_ok else f"需要 64 位 Python 3.10+，当前为 {bits} 位 {ver}"
    return BinaryCheck(
        path=str(Path(executable).resolve()),
        valid=True,
        version=ver,
        bits=bits,
        core_supported=core_ok,
        full_supported=full_ok,
        error=err,
    )


def _find_python_candidates(roots: list[Path]) -> list[str]:
    candidates: list[str] = []
    for root in roots:
        for rel in (
            "Scripts/python.exe",
            "python.exe",
            ".build-runtime/Scripts/python.exe",
            ".venv/Scripts/python.exe",
            "venv/Scripts/python.exe",
            "python/python.exe",
        ):
            p = root / rel
            if p.is_file():
                candidates.append(str(p))
    # 环境变量与 PATH 中的 python（跳过 NVDA 内嵌解释器）
    for env_key in ("VOICE_PROMPTER_PYTHON", "CONDA_PREFIX"):
        val = os.environ.get(env_key, "").strip()
        if val:
            p = Path(val)
            if p.is_dir():
                p = p / "python.exe"
            if p.is_file():
                candidates.append(str(p))
    which_py = shutil.which("python")
    if which_py:
        candidates.append(which_py)
    if sys.executable and Path(sys.executable).name.lower().startswith("python"):
        candidates.append(sys.executable)
    # 常见 Windows 安装位置
    local_app = Path(os.environ.get("LOCALAPPDATA", ""))
    home = Path.home()
    for pattern_root in (home / "miniconda3", home / "anaconda3", local_app / "Programs" / "Python"):
        if pattern_root.is_dir():
            direct = pattern_root / "python.exe"
            if direct.is_file():
                candidates.append(str(direct))
            for sub in sorted(pattern_root.glob("Python3*"), reverse=True):
                exe = sub / "python.exe"
                if exe.is_file():
                    candidates.append(str(exe))
    seen = set()
    unique = []
    for item in candidates:
        key = os.path.normcase(os.path.abspath(item))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


_RUNTIME_CACHE: dict[tuple[str, str, str], RuntimeSelection] = {}


def clear_runtime_cache() -> None:
    _RUNTIME_CACHE.clear()


def directory_has_runtime(target_dir: str) -> bool:
    """判断指定目录内是否已包含 Python 解释器或冻结版 Sidecar。"""
    if not target_dir:
        return True
    root = Path(target_dir)
    if not root.is_dir():
        return False
    for rel in (
        "Scripts/python.exe",
        "python.exe",
        ".build-runtime/Scripts/python.exe",
        ".venv/Scripts/python.exe",
        "venv/Scripts/python.exe",
        "python/python.exe",
        "VoicePrompterSidecar.exe",
        "sidecar/VoicePrompterSidecar.exe",
    ):
        if (root / rel).is_file():
            return True
    return False


def ensure_runtime_venv(
    target_dir: str,
    *,
    addon_root: Path | None = None,
    source_root: Path | None = None,
) -> tuple[bool, str]:
    """若用户指定了全新空目录作为运行环境目录，自动使用系统 64 位 Python 初始化独立 venv。"""
    target_dir = (target_dir or "").strip()
    if not target_dir or directory_has_runtime(target_dir):
        return True, ""
    base = _resolve_runtime_uncached("", addon_root=addon_root, source_root=source_root)
    if not base.python.valid or not base.python.core_supported:
        return False, base.python.error or "系统未找到可用的 64 位 Python 3.10+ 来初始化新运行环境目录"
    target_path = Path(target_dir)
    try:
        target_path.mkdir(parents=True, exist_ok=True)
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        completed = subprocess.run(
            [base.python.path, "-m", "venv", str(target_path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=120, creationflags=creationflags,
        )
        if completed.returncode != 0:
            err = (completed.stderr or completed.stdout or "").strip()
            return False, f"初始化运行环境失败：{err[:160]}"
    except Exception as exc:
        return False, f"初始化运行环境异常：{exc}"
    clear_runtime_cache()
    return True, f"已在 {target_path} 创建独立运行环境"


def resolve_runtime(
    configured_dir: str = "",
    addon_root: Path | None = None,
    source_root: Path | None = None,
    use_cache: bool = True,
) -> RuntimeSelection:
    """按优先级解析 Sidecar：配置目录 -> 插件内置目录 -> 源码目录（带缓存避免阻塞 UI）。"""
    cache_key = (str(configured_dir or ""), str(addon_root or ""), str(source_root or ""))
    if use_cache and cache_key in _RUNTIME_CACHE:
        return _RUNTIME_CACHE[cache_key]
    result = _resolve_runtime_uncached(configured_dir, addon_root, source_root)
    if use_cache:
        _RUNTIME_CACHE[cache_key] = result
    return result


def _resolve_runtime_uncached(
    configured_dir: str = "",
    addon_root: Path | None = None,
    source_root: Path | None = None,
) -> RuntimeSelection:
    search_roots: list[Path] = []
    if configured_dir and os.path.isdir(configured_dir):
        search_roots.append(Path(configured_dir))
    if addon_root:
        search_roots.append(Path(addon_root))
        search_roots.append(Path(addon_root) / "sidecar")
    if source_root:
        search_roots.append(Path(source_root))
        search_roots.append(Path(source_root) / "sidecar")

    # 1. 优先寻找冻结的 VoicePrompterSidecar.exe
    for root in search_roots:
        for rel in (
            "VoicePrompterSidecar.exe",
            "sidecar/VoicePrompterSidecar.exe",
            "VoicePrompterRecognizer.exe",
        ):
            exe = root / rel
            if exe.is_file():
                return RuntimeSelection(
                    mode="frozen",
                    sidecar=SidecarTarget(path=str(exe.resolve()), mode="frozen", valid=True),
                )

    # 2. 寻找源码版 sidecar/main.py
    sidecar_script: Path | None = None
    for root in search_roots:
        for rel in ("main.py", "sidecar/main.py"):
            cand = root / rel
            if cand.is_file():
                sidecar_script = cand.resolve()
                break
        if sidecar_script is not None:
            break

    if sidecar_script is None:
        return RuntimeSelection(
            mode="source",
            sidecar=SidecarTarget(valid=False, error="未找到 sidecar/main.py 或独立识别程序"),
            problems=("未找到识别后台程序（sidecar/main.py）",),
        )

    runtime_mgr = sidecar_script.parent / "runtime_manager.py"
    py_candidates = _find_python_candidates([*search_roots, sidecar_script.parent.parent])
    best_python = BinaryCheck(valid=False, error="未找到 64 位 Python 3.10+ 环境")
    for exe in py_candidates:
        checked = _probe_python(exe)
        if checked.valid and checked.core_supported:
            best_python = checked
            break
        if checked.valid and not best_python.valid:
            best_python = checked

    problems = []
    if not best_python.valid or not best_python.core_supported:
        problems.append(best_python.error or "缺少 64 位 Python 运行环境")
    return RuntimeSelection(
        mode="source",
        sidecar=SidecarTarget(path=str(sidecar_script), mode="source", valid=True),
        python=best_python,
        script_runtime_manager=str(runtime_mgr) if runtime_mgr.is_file() else "",
        problems=tuple(problems),
    )
