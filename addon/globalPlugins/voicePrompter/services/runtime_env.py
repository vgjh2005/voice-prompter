"""识别 Sidecar 运行环境严格解析与零基础独立 Python 3.13.5 自动搭建引擎。

核心原则：
1. 严格隔离：只要用户指定了“识别运行环境目录”，就绝对只在该目录内查找 Python/Sidecar，
   绝不偷偷回退读取本机的 Miniconda、系统 PATH 或其他目录的 Python；
2. 真正从零搭建（0 依赖、甚至本机完全未安装 Python 也可搭建）：
   当目标目录为空/未初始化时，自动下载官方 64 位独立便携版 Python 3.13.5（约 10.4 MB，
   国内直连模式优先华为云 / npmmirror 绕过代理）并校验 SHA-256、配置 python313._pth，
   再直接从国内清华 PyPI 镜像引导安装 pip/setuptools/wheel，全程不依赖宿主电脑任何 Python 环境。
"""
from __future__ import annotations

import hashlib
import html
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..config import DEFAULT_DATA_ROOT

USER_AGENT = "VoicePrompterV2/2.0"
DEFAULT_MANAGED_RUNTIME_DIR = DEFAULT_DATA_ROOT / "runtime"

EMBED_PYTHON_VERSION = "3.13.5"
EMBED_PYTHON_TAG = "313"
EMBED_PYTHON_FILENAME = f"python-{EMBED_PYTHON_VERSION}-embed-amd64.zip"
EMBED_PYTHON_SIZE = 10903542
EMBED_PYTHON_SHA256 = "7d2650fd9d1b9d002d4a315d5f354247fd6a44f30517c7ef577b08f57a0fb6d9"

_EMBED_MIRRORS: dict[str, tuple[tuple[str, bool], ...]] = {
    "cn_direct": (
        (f"https://mirrors.huaweicloud.com/python/{EMBED_PYTHON_VERSION}/{EMBED_PYTHON_FILENAME}", True),
        (f"https://registry.npmmirror.com/-/binary/python/{EMBED_PYTHON_VERSION}/{EMBED_PYTHON_FILENAME}", True),
        (f"https://www.python.org/ftp/python/{EMBED_PYTHON_VERSION}/{EMBED_PYTHON_FILENAME}", False),
    ),
    "auto": (
        (f"https://mirrors.huaweicloud.com/python/{EMBED_PYTHON_VERSION}/{EMBED_PYTHON_FILENAME}", False),
        (f"https://www.python.org/ftp/python/{EMBED_PYTHON_VERSION}/{EMBED_PYTHON_FILENAME}", False),
    ),
    "official": (
        (f"https://www.python.org/ftp/python/{EMBED_PYTHON_VERSION}/{EMBED_PYTHON_FILENAME}", False),
        (f"https://mirrors.huaweicloud.com/python/{EMBED_PYTHON_VERSION}/{EMBED_PYTHON_FILENAME}", False),
    ),
}

_PYPI_SIMPLE_MIRRORS: dict[str, tuple[tuple[str, bool], ...]] = {
    "cn_direct": (
        ("https://pypi.tuna.tsinghua.edu.cn/simple", True),
        ("https://pypi.org/simple", False),
    ),
    "auto": (
        ("https://pypi.tuna.tsinghua.edu.cn/simple", False),
        ("https://pypi.org/simple", False),
    ),
    "official": (
        ("https://pypi.org/simple", False),
    ),
}

_PYTHON_REL_CANDIDATES = (
    "python.exe",
    "Scripts/python.exe",
    ".build-runtime/Scripts/python.exe",
    ".venv/Scripts/python.exe",
    "venv/Scripts/python.exe",
    "python/python.exe",
)
_HREF_RE = re.compile(r'href\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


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
    strict_directory: str = ""
    needs_bootstrap: bool = False
    target_dir: str = ""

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
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=8, creationflags=creationflags,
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


def _find_python_in_roots(roots: list[Path]) -> list[str]:
    candidates: list[str] = []
    for root in roots:
        if not root or not root.is_dir():
            continue
        for rel in _PYTHON_REL_CANDIDATES:
            p = root / rel
            if p.is_file():
                candidates.append(str(p))
    seen = set()
    unique = []
    for item in candidates:
        key = os.path.normcase(os.path.abspath(item))
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _find_system_python_candidates(roots: list[Path]) -> list[str]:
    """仅在用户未指定运行环境目录（留空自动查找）时才探测本机 Python。"""
    candidates = _find_python_in_roots(roots)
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


def check_wipe_safety(target_dir: str) -> tuple[bool, str]:
    """校验目标运行环境目录是否允许一键清空，严防误删系统盘、用户目录或系统/Conda 公共 Python。"""
    raw = (target_dir or "").strip()
    if not raw:
        raw = str(DEFAULT_MANAGED_RUNTIME_DIR)
    p = Path(raw).resolve()
    # 拒绝盘符根目录、系统目录、用户主目录及常见公共目录
    if p == p.parent:
        return False, "禁止清空磁盘根目录"
    home = Path.home().resolve()
    forbidden = {
        home,
        home / "Desktop",
        home / "Documents",
        home / "Downloads",
        home / "miniconda3",
        home / "anaconda3",
        Path(os.environ.get("SystemRoot", r"C:\Windows")).resolve(),
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")).resolve(),
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")).resolve(),
    }
    local_app = Path(os.environ.get("LOCALAPPDATA", str(home))).resolve()
    if p in forbidden:
        return False, f"检测到 {p} 属于系统或公共目录，已禁止清空"
    low = str(p).lower()
    if (
        str(local_app / "programs" / "python").lower() in low
        or "\\miniconda" in low
        or "\\anaconda" in low
        or low.startswith(str(Path(os.environ.get("ProgramFiles", r"C:\Program Files")).resolve()).lower())
        or low.startswith(str(Path(os.environ.get("SystemRoot", r"C:\Windows")).resolve()).lower())
    ):
        return False, f"检测到 {p} 属于系统或 Conda 公共 Python 环境，为防误删已禁止自动清空；请另建独立目录"
    return True, str(p)


def wipe_runtime_directory(target_dir: str) -> tuple[bool, int, str]:
    """清空指定独立运行环境目录内的全部文件与子文件夹，将其还原为空文件夹。"""
    import time as _time

    ok, info = check_wipe_safety(target_dir)
    if not ok:
        return False, 0, info
    root = Path(info)
    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)
        clear_runtime_cache()
        return True, 0, f"运行环境目录 {root} 已为空"
    if not root.is_dir():
        return False, 0, f"目标路径不是文件夹：{root}"

    freed = 0
    for item in root.rglob("*"):
        if item.is_file():
            try:
                freed += item.stat().st_size
            except OSError:
                pass

    last_err = ""
    for attempt in range(4):
        leftovers = []
        for child in list(root.iterdir()):
            try:
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink(missing_ok=True)
            except OSError as exc:
                leftovers.append(child.name)
                last_err = str(exc)
        if not leftovers:
            clear_runtime_cache()
            return True, freed, f"已清空运行环境目录 {root}（现为空文件夹），共释放 {freed / (1024 * 1024):.1f} MB 空间"
        if attempt < 3:
            _time.sleep(0.5)

    clear_runtime_cache()
    return False, freed, f"部分文件仍被其他程序占用，未能完全清空：{last_err}"


def directory_has_runtime(target_dir: str) -> bool:
    """判断指定目录内是否已包含独立 Python 解释器或冻结版 Sidecar。"""
    target_dir = (target_dir or "").strip()
    if not target_dir:
        return False
    root = Path(target_dir)
    if not root.is_dir():
        return False
    for rel in (*_PYTHON_REL_CANDIDATES, "VoicePrompterSidecar.exe", "sidecar/VoicePrompterSidecar.exe"):
        if (root / rel).is_file():
            return True
    return False


def _urlopen(req: urllib.request.Request, timeout: float, bypass_proxy: bool):
    if bypass_proxy:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _download_file(
    url: str,
    target: Path,
    *,
    expected_sha256: str = "",
    bypass_proxy: bool = False,
    timeout: float = 30.0,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    hasher = hashlib.sha256()
    done = 0
    with _urlopen(req, timeout=timeout, bypass_proxy=bypass_proxy) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        with part.open("wb") as out:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("已取消独立 Python 搭建")
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                hasher.update(chunk)
                done += len(chunk)
                if on_progress:
                    on_progress(done, total)
    if expected_sha256 and hasher.hexdigest().lower() != expected_sha256.lower():
        part.unlink(missing_ok=True)
        raise RuntimeError(f"下载文件 SHA-256 校验失败：{target.name}")
    os.replace(part, target)
    return target


def _python_has_pip(python_exe: Path) -> bool:
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        res = subprocess.run(
            [str(python_exe), "-m", "pip", "--version"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, creationflags=creationflags,
        )
        return res.returncode == 0
    except Exception:
        return False


def _format_pip_line_cn(raw: str) -> str:
    """将 pip 常见英文输出转成直观中文进度描述（正在解析/正在下载/正在安装）。"""
    txt = (raw or "").strip()
    if not txt:
        return ""
    if txt.startswith("Collecting "):
        return f"正在解析依赖：{txt[len('Collecting '):].strip()[:120]}"
    if txt.startswith("Downloading "):
        return f"正在下载依赖包：{txt[len('Downloading '):].strip()[:120]}"
    if txt.startswith("Using cached "):
        return f"正在复用本地依赖缓存：{txt[len('Using cached '):].strip()[:120]}"
    if txt.startswith("Processing "):
        return f"正在读取本地安装包：{Path(txt[len('Processing '):].strip()).name}"
    if txt.startswith("Installing collected packages:"):
        return f"正在安装依赖包：{txt.split(':', 1)[1].strip()[:120]}"
    if txt.startswith("Successfully installed "):
        return f"依赖安装完成：{txt[len('Successfully installed '):].strip()[:120]}"
    if txt.startswith("Building wheel for "):
        return f"正在编译构建：{txt[len('Building wheel for '):].strip()[:120]}"
    return txt[:160]
def _resolve_pip_wheel_url(simple_index_url: str, bypass_proxy: bool, timeout: float = 20.0) -> tuple[str, str, str]:
    page_url = simple_index_url.rstrip("/") + "/pip/"
    req = urllib.request.Request(page_url, headers={"User-Agent": USER_AGENT})
    with _urlopen(req, timeout=timeout, bypass_proxy=bypass_proxy) as resp:
        body = resp.read().decode("utf-8", errors="replace")
    best: tuple[tuple[int, ...], str, str, str] | None = None
    for raw_href in _HREF_RE.findall(body):
        href = html.unescape(raw_href)
        url_part, _, frag = href.partition("#")
        fname = urllib.parse.unquote(url_part.rsplit("/", 1)[-1])
        m = re.match(r"^pip-(\d+(?:\.\d+)*)-py3-none-any\.whl$", fname, re.IGNORECASE)
        if not m:
            continue
        ver_tuple = tuple(int(x) for x in m.group(1).split("."))
        sha = frag.split("=", 1)[1].strip() if frag.lower().startswith("sha256=") else ""
        full_url = urllib.parse.urljoin(page_url, url_part)
        if best is None or ver_tuple > best[0]:
            best = (ver_tuple, full_url, fname, sha)
    if best is None:
        raise RuntimeError(f"在 {page_url} 未找到 pip wheel")
    return best[1], best[2], best[3]


def _bootstrap_pip_into_python(
    python_exe: Path,
    *,
    mirror: str = "cn_direct",
    pypi_simple_url: str | None = None,
    on_status: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> None:
    """直接通过 PyPI 的 pip wheel 引导安装 pip/setuptools/wheel（无需海外 bootstrap.pypa.io，且不受 ._pth 忽略 PYTHONPATH 影响）。"""
    candidates = [(pypi_simple_url, False)] if pypi_simple_url else list(_PYPI_SIMPLE_MIRRORS.get(mirror, _PYPI_SIMPLE_MIRRORS["cn_direct"]))
    bootstrap_dir = python_exe.parent / ".bootstrap"
    bootstrap_dir.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None

    for idx_url, bypass in candidates:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("已取消独立 Python 搭建")
        try:
            route = "（国内直连，免代理）" if bypass else ""
            if on_status:
                on_status(f"正在从 {idx_url} 获取 pip 引导包{route}…")
            whl_url, whl_name, whl_sha = _resolve_pip_wheel_url(idx_url, bypass_proxy=bypass)
            whl_path = bootstrap_dir / whl_name
            last_pip_pct = [-1]

            def on_pip_dl(done: int, total: int, name=whl_name) -> None:
                if total <= 0:
                    return
                pct = int(round((done / total) * 100))
                if pct != last_pip_pct[0] and (pct % 20 == 0 or pct == 100):
                    last_pip_pct[0] = pct
                    if on_status:
                        on_status(f"正在下载 pip 引导包（{name}）：{pct}%（{done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MiB）")

            _download_file(
                whl_url, whl_path, expected_sha256=whl_sha,
                bypass_proxy=bypass, cancel_event=cancel_event, on_progress=on_pip_dl,
            )
            if on_status:
                on_status(f"正在安装 pip / setuptools / wheel 到独立运行环境{route}…")
            host = urllib.parse.urlparse(idx_url).hostname or ""
            pip_args = [
                "--no-warn-script-location",
                "--disable-pip-version-check",
                "--ignore-installed",
                "-i", idx_url,
            ]
            if host:
                pip_args.extend(["--trusted-host", host])
            pip_args.extend([str(whl_path), "setuptools", "wheel"])

            # 注意：embeddable Python 的 python313._pth 会忽略 PYTHONPATH；
            # 且 Windows 上 pip 要求 sys.argv[0] 以 __main__.py 结尾才允许自安装，
            # 因此通过 -c 插入 pip wheel 到 sys.path 并设置 __main__.py 路径调用 runpy.run_module("pip")。
            runner = (
                "import os, runpy, sys; "
                "sys.path.insert(0, sys.argv[1]); "
                "sys.argv = [os.path.join(sys.argv[1], 'pip', '__main__.py'), 'install', *sys.argv[2:]]; "
                "runpy.run_module('pip', run_name='__main__')"
            )
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PIP_PROGRESS_BAR"] = "off"
            if bypass:
                for k in _PROXY_ENV_KEYS:
                    env.pop(k, None)
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            proc = subprocess.Popen(
                [str(python_exe), "-u", "-c", runner, str(whl_path), "--progress-bar", "off", *pip_args],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1,
                env=env, creationflags=creationflags,
            )
            try:
                assert proc.stdout is not None
                for line in proc.stdout:
                    if cancel_event is not None and cancel_event.is_set():
                        proc.terminate()
                        raise InterruptedError("已取消独立 Python 搭建")
                    txt = _format_pip_line_cn(line)
                    if txt and on_status:
                        on_status(txt)
                code = proc.wait()
                if code != 0:
                    raise RuntimeError(f"pip 引导安装失败（退出码 {code}）")
            finally:
                if proc.poll() is None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            return
        except InterruptedError:
            raise
        except Exception as exc:
            last_err = exc
            if on_status:
                on_status(f"pip 源 {idx_url} 失败，尝试下一个源：{exc}")

    raise RuntimeError(f"无法为独立 Python 安装 pip：{last_err}")


def _configure_embed_pth(target_path: Path) -> None:
    """启用 embeddable Python 的 site-packages 支持（写入 python313._pth 并创建 Lib/site-packages）。"""
    (target_path / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)
    pth_files = list(target_path.glob("python*._pth"))
    pth_path = pth_files[0] if pth_files else (target_path / f"python{EMBED_PYTHON_TAG}._pth")
    zip_files = list(target_path.glob("python*.zip"))
    stdlib_zip = zip_files[0].name if zip_files else f"python{EMBED_PYTHON_TAG}.zip"
    pth_path.write_text(f"{stdlib_zip}\n.\nLib\\site-packages\nimport site\n", encoding="utf-8")


def bootstrap_standalone_python(
    target_dir: str,
    *,
    mirror: str = "cn_direct",
    on_status: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    python_urls: list[tuple[str, bool, str]] | None = None,
    pypi_simple_url: str | None = None,
) -> tuple[bool, str]:
    """在任意空目录中完全从零搭建独立 64 位 Python 3.13.5 + pip（绝不依赖本机任何外部 Python）。"""
    target_dir = (target_dir or "").strip() or str(DEFAULT_MANAGED_RUNTIME_DIR)
    target_path = Path(target_dir)
    target_path.mkdir(parents=True, exist_ok=True)

    # 若目录中已有可用的 Python，检查 pip 即可（不覆盖已有环境）
    existing = _find_python_in_roots([target_path])
    for exe in existing:
        checked = _probe_python(exe)
        if checked.valid and checked.core_supported:
            exe_path = Path(checked.path)
            if not _python_has_pip(exe_path):
                try:
                    _configure_embed_pth(exe_path.parent)
                    _bootstrap_pip_into_python(
                        exe_path, mirror=mirror, pypi_simple_url=pypi_simple_url,
                        on_status=on_status, cancel_event=cancel_event,
                    )
                except InterruptedError:
                    return False, "已取消独立 Python 环境搭建"
                except Exception as exc:
                    return False, str(exc)
            clear_runtime_cache()
            return True, ""

    bootstrap_dir = target_path / ".bootstrap"
    bootstrap_dir.mkdir(parents=True, exist_ok=True)
    zip_path = bootstrap_dir / EMBED_PYTHON_FILENAME

    if python_urls is not None:
        mirror_entries = list(python_urls)
    else:
        mirror_entries = [(u, bp, EMBED_PYTHON_SHA256) for u, bp in _EMBED_MIRRORS.get(mirror, _EMBED_MIRRORS["cn_direct"])]

    try:
        downloaded = False
        last_err: Exception | None = None
        for url, bypass, sha in mirror_entries:
            if cancel_event is not None and cancel_event.is_set():
                return False, "已取消独立 Python 环境搭建"
            route = "（国内直连，免代理）" if bypass else ""
            if on_status:
                on_status(f"正在从零下载独立 64 位 Python {EMBED_PYTHON_VERSION}（约 10.4 MB）{route}…")
            last_pct = [-1]

            def on_prog(done: int, total: int) -> None:
                if total <= 0:
                    return
                pct = int(round((done / total) * 100))
                if pct != last_pct[0] and (pct % 10 == 0 or pct == 100):
                    last_pct[0] = pct
                    if on_status:
                        on_status(f"下载独立 Python {EMBED_PYTHON_VERSION}：{pct}%（{done / (1024 * 1024):.1f} / {total / (1024 * 1024):.1f} MiB）")

            try:
                _download_file(
                    url, zip_path, expected_sha256=sha,
                    bypass_proxy=bypass, cancel_event=cancel_event, on_progress=on_prog,
                )
                downloaded = True
                break
            except InterruptedError:
                return False, "已取消独立 Python 环境搭建"
            except Exception as exc:
                last_err = exc
                if on_status:
                    on_status(f"Python 下载源不可用，切换下一个镜像：{exc}")

        if not downloaded:
            return False, f"下载独立 Python {EMBED_PYTHON_VERSION} 失败：{last_err}"

        if on_status:
            on_status(f"正在解压独立 Python {EMBED_PYTHON_VERSION} 到 {target_path}…")
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = zf.infolist()
            total_members = max(1, len(members))
            last_ex_pct = -1
            for idx, info in enumerate(members, 1):
                if cancel_event is not None and cancel_event.is_set():
                    return False, "已取消独立 Python 环境搭建"
                zf.extract(info, target_path)
                pct = int(round((idx / total_members) * 100))
                if on_status and (pct - last_ex_pct >= 15 or idx == total_members):
                    last_ex_pct = pct
                    on_status(f"正在解压独立 Python {EMBED_PYTHON_VERSION}（{idx}/{total_members}，{pct}%）：{info.filename}")
        if on_status:
            on_status("正在配置独立 Python 路径文件 python313._pth…")
        _configure_embed_pth(target_path)

        python_exe = target_path / "python.exe"
        checked = _probe_python(str(python_exe))
        if not checked.valid or not checked.core_supported:
            return False, f"解压后的独立 Python 无法启动：{checked.error}"

        if not _python_has_pip(python_exe):
            _bootstrap_pip_into_python(
                python_exe, mirror=mirror, pypi_simple_url=pypi_simple_url,
                on_status=on_status, cancel_event=cancel_event,
            )
            if not _python_has_pip(python_exe):
                return False, "独立 Python 已解压，但 pip 引导校验未通过"

        shutil.rmtree(bootstrap_dir, ignore_errors=True)
        clear_runtime_cache()
        return True, f"已从零搭建独立 Python {checked.version} 运行环境（{target_path}）"
    except InterruptedError:
        return False, "已取消独立 Python 环境搭建"
    except Exception as exc:
        return False, f"从零搭建独立运行环境失败：{exc}"


def resolve_runtime(
    configured_dir: str = "",
    addon_root: Path | None = None,
    source_root: Path | None = None,
    use_cache: bool = True,
) -> RuntimeSelection:
    """解析 Sidecar 运行环境：指定目录时严格隔离（绝不回退本机其他 Python）；留空时优先托管目录再自动查找。"""
    cache_key = (str(configured_dir or "").strip(), str(addon_root or ""), str(source_root or ""))
    if use_cache and cache_key in _RUNTIME_CACHE:
        return _RUNTIME_CACHE[cache_key]
    result = _resolve_runtime_uncached(cache_key[0], addon_root, source_root)
    if use_cache:
        _RUNTIME_CACHE[cache_key] = result
    return result


def _resolve_runtime_uncached(
    configured_dir: str = "",
    addon_root: Path | None = None,
    source_root: Path | None = None,
) -> RuntimeSelection:
    configured_dir = (configured_dir or "").strip()

    # 1. 查找冻结版 Sidecar（若指定目录，优先仅查指定目录；否则查插件内置目录）
    frozen_roots: list[Path] = []
    if configured_dir:
        if os.path.isdir(configured_dir):
            frozen_roots.append(Path(configured_dir))
    else:
        for r in (DEFAULT_MANAGED_RUNTIME_DIR, addon_root, source_root):
            if r:
                frozen_roots.append(Path(r))
                frozen_roots.append(Path(r) / "sidecar")

    for root in frozen_roots:
        for rel in ("VoicePrompterSidecar.exe", "sidecar/VoicePrompterSidecar.exe", "VoicePrompterRecognizer.exe"):
            exe = root / rel
            if exe.is_file():
                return RuntimeSelection(
                    mode="frozen",
                    sidecar=SidecarTarget(path=str(exe.resolve()), mode="frozen", valid=True),
                    strict_directory=configured_dir,
                    target_dir=configured_dir or str(root),
                )

    # 2. 查找源码版 sidecar/main.py（永远允许从插件自身目录加载 sidecar 脚本）
    script_roots: list[Path] = []
    if configured_dir and os.path.isdir(configured_dir):
        script_roots.append(Path(configured_dir))
    if addon_root:
        script_roots.append(Path(addon_root))
        script_roots.append(Path(addon_root) / "sidecar")
    if source_root:
        script_roots.append(Path(source_root))
        script_roots.append(Path(source_root) / "sidecar")

    sidecar_script: Path | None = None
    for root in script_roots:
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
            strict_directory=configured_dir,
            target_dir=configured_dir or str(DEFAULT_MANAGED_RUNTIME_DIR),
        )

    runtime_mgr = sidecar_script.parent / "runtime_manager.py"

    # 3. 解析 Python：
    #    - 若用户显式指定了运行环境目录，则【严格只在】该目录内查找 Python，绝不读取本机其他 Python！
    #    - 若用户留空，则优先托管目录 %LOCALAPPDATA%\VoicePrompterV2\runtime，再按需探测本机 64 位 Python。
    if configured_dir:
        py_candidates = _find_python_in_roots([Path(configured_dir)]) if os.path.isdir(configured_dir) else []
        target_dir = configured_dir
    else:
        auto_roots = [DEFAULT_MANAGED_RUNTIME_DIR]
        if addon_root:
            auto_roots.append(Path(addon_root))
        if source_root:
            auto_roots.append(Path(source_root))
        auto_roots.append(sidecar_script.parent.parent)
        py_candidates = _find_system_python_candidates(auto_roots)
        target_dir = str(DEFAULT_MANAGED_RUNTIME_DIR)

    best_python = BinaryCheck(
        valid=False,
        error=(
            f"指定运行环境目录 {configured_dir} 尚未初始化独立 Python（不会借用本机其他目录的 Python）"
            if configured_dir else "本机未找到 64 位 Python 3.10+ 环境"
        ),
    )
    for exe in py_candidates:
        checked = _probe_python(exe)
        if checked.valid and checked.core_supported:
            best_python = checked
            break
        if checked.valid and not best_python.valid:
            best_python = checked

    problems: list[str] = []
    needs_bootstrap = False
    if not best_python.valid or not best_python.core_supported:
        needs_bootstrap = True
        if configured_dir:
            problems.append(
                f"指定目录 {configured_dir} 尚未搭建独立运行环境；点击「一键智能部署所选模型」将自动下载独立 Python {EMBED_PYTHON_VERSION} 从零搭建"
            )
        else:
            problems.append(
                f"未检测到可用 64 位 Python；点击「一键智能部署所选模型」将在 {target_dir} 自动下载独立 Python {EMBED_PYTHON_VERSION} 从零搭建"
            )

    return RuntimeSelection(
        mode="source",
        sidecar=SidecarTarget(path=str(sidecar_script), mode="source", valid=True),
        python=best_python,
        script_runtime_manager=str(runtime_mgr) if runtime_mgr.is_file() else "",
        problems=tuple(problems),
        strict_directory=configured_dir,
        needs_bootstrap=needs_bootstrap,
        target_dir=target_dir,
    )


def delete_local_model_tiers(model_dir: str | Path, tiers: list[str] | tuple[str, ...]) -> tuple[list[str], int, list[str]]:
    """无需运行环境/Sidecar，直接从磁盘删除指定档位模型及其临时分片目录。

    返回 `(removed_tiers, freed_bytes, errors)`。
    """
    root = Path(model_dir)
    removed: list[str] = []
    freed = 0
    errors: list[str] = []
    for raw_tier in tiers:
        tier = str(raw_tier).strip().lower()
        if not tier or "/" in tier or "\\" in tier or ".." in tier:
            continue
        existed = False
        tier_err = False
        for folder in (root / tier, root / ".staging" / tier, root / ".staging" / f"{tier}-import"):
            if not folder.exists():
                continue
            existed = True
            for item in folder.rglob("*"):
                if item.is_file():
                    try:
                        freed += item.stat().st_size
                    except OSError:
                        pass
            try:
                shutil.rmtree(folder)
            except OSError as exc:
                tier_err = True
                errors.append(f"{tier}（{folder.name}）：{exc}")
        if existed and not tier_err:
            removed.append(tier)
    return removed, freed, errors


def clear_local_deploy_cache(model_dir: str | Path, wheel_cache_dir: str | Path | None = None) -> tuple[int, list[str]]:
    """无需运行环境/Sidecar，直接清理本地 wheel-cache 与模型下载分片缓存目录（.staging）。"""
    cache_root = Path(wheel_cache_dir) if wheel_cache_dir else (Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "VoicePrompterV2" / "wheel-cache")
    staging_root = Path(model_dir) / ".staging"
    freed = 0
    errors: list[str] = []

    if cache_root.is_dir():
        for item in list(cache_root.rglob("*")):
            if item.is_file():
                try:
                    sz = item.stat().st_size
                    item.unlink()
                    freed += sz
                except OSError as exc:
                    errors.append(f"{item.name}：{exc}")

    if staging_root.exists():
        for item in staging_root.rglob("*"):
            if item.is_file():
                try:
                    freed += item.stat().st_size
                except OSError:
                    pass
        try:
            shutil.rmtree(staging_root)
        except OSError as exc:
            errors.append(f".staging：{exc}")

    return freed, errors

