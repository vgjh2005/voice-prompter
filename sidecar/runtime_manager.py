"""运行环境检测、国内免代理镜像加速、多线程 CUDA 部署、硬件推荐与缓存清理引擎（零第三方顶层导入）。

核心特性：
1. 轻量档（core）：SenseVoiceSmall + FireRedASR-AED-L 共用（numpy, sounddevice, soxr, sherpa-onnx）；
2. 完整 CUDA 档（full）：8 线程分片断点续传下载 CUDA 12.6 版 PyTorch wheel（cn_direct 优先走南大/阿里云国内镜像绕过代理！），
   按“--no-deps qwen-asr → 本地 CUDA wheel → 其余固定依赖”安全顺序安装并自动复核修复；
3. 磁盘缓存管理与基于本机 GPU/显存的自动模型勾选推荐。
"""
from __future__ import annotations

import html
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from .config import DEFAULT_DATA_ROOT
from .parallel_download import USER_AGENT, download_parallel

BASE_PACKAGES = ("numpy", "sounddevice", "soxr")
SHERPA_PACKAGES = ("sherpa-onnx", "sherpa-onnx-core")
CORE_PACKAGES = (*BASE_PACKAGES, *SHERPA_PACKAGES)
FULL_EXTRA_PACKAGES = ("torch", "transformers", "accelerate", "qwen-asr", "librosa", "soundfile", "nagisa")
QWEN_PACKAGES = FULL_EXTRA_PACKAGES

CUDA_INDEX_URL = "https://download.pytorch.org/whl/cu126"
CN_CUDA_INDEXES = (
    "https://mirrors.nju.edu.cn/pytorch/whl/cu126",
    "https://mirrors.aliyun.com/pytorch-wheels/cu126",
)
CN_PYPI_INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
CN_PYPI_HOST = "pypi.tuna.tsinghua.edu.cn"
CUDA_TAG = "cu126"
DEFAULT_WHEEL_CACHE = DEFAULT_DATA_ROOT / "wheel-cache"

LLAMA_RELEASE_TAG = "b13681"
LLAMA_VULKAN_ZIP = f"llama-{LLAMA_RELEASE_TAG}-bin-win-vulkan-x64.zip"
LLAMA_VULKAN_URLS = (
    (f"https://gh-proxy.com/https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}/{LLAMA_VULKAN_ZIP}", True),
    (f"https://mirror.ghproxy.com/https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}/{LLAMA_VULKAN_ZIP}", True),
    (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_RELEASE_TAG}/{LLAMA_VULKAN_ZIP}", False),
)

TIER_ORDER = ("low", "medium_gguf", "high_gguf", "vad_neural", "medium", "high", "firered", "aligner")
TIER_RUNTIME_KIND = {
    "low": "sensevoice",
    "medium_gguf": "llama",
    "high_gguf": "llama",
    "vad_neural": "sherpa",
    "medium": "qwen",
    "high": "qwen",
    "firered": "firered",
    "aligner": "qwen",
}
TIER_DISPLAY_SHORT = {
    "low": "轻量档",
    "medium_gguf": "Qwen3-0.6B GGUF",
    "high_gguf": "Qwen3-1.7B GGUF",
    "vad_neural": "神经网络 VAD",
    "medium": "平衡档(原精度)",
    "high": "高精度档(原精度)",
    "firered": "FireRedASR",
    "aligner": "LRC 自动打轴",
}


def find_llama_server(model_dir: str | Path | None = None) -> Path | None:
    """按隔离优先顺序查找本机可用的 llama-server.exe（支持 Vulkan 与 CPU）。"""
    candidates = [Path(sys.prefix) / "llama_vulkan" / "llama-server.exe"]
    if model_dir:
        candidates.append(Path(model_dir) / ".runtime" / "llama_vulkan" / "llama-server.exe")
    candidates.append(DEFAULT_DATA_ROOT / "runtime" / "llama_vulkan" / "llama-server.exe")
    for exe in candidates:
        try:
            if exe.is_file():
                return exe
        except OSError:
            continue
    return None


def install_llama_vulkan(
    on_status: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    *,
    mirror: str = "cn_direct",
    cache_dir: Path = DEFAULT_WHEEL_CACHE,
) -> Path:
    """下载并原子解压 llama.cpp Vulkan/CPU 轻量推理引擎（约 30 MB，与 sherpa/PyTorch 完全独立）。"""
    existing = find_llama_server()
    if existing is not None and existing.parent == (Path(sys.prefix) / "llama_vulkan"):
        return existing

    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / LLAMA_VULKAN_ZIP
    urls = list(LLAMA_VULKAN_URLS)
    if mirror == "official":
        urls = [u for u in urls if not u[1]] + [u for u in urls if u[1]]

    if not (zip_path.is_file() and zip_path.stat().st_size > 1_000_000):
        last_err: Exception | None = None
        for url, bypass_proxy in urls:
            if cancel_event is not None and cancel_event.is_set():
                raise InterruptedError("已取消下载 Vulkan 推理引擎")
            try:
                if on_status:
                    on_status(f"正在下载 Vulkan/CPU 轻量引擎 {LLAMA_VULKAN_ZIP}…")
                download_parallel(
                    url, zip_path, workers=4, timeout=20.0, retries=3,
                    cancel_event=cancel_event, bypass_proxy=bypass_proxy,
                )
                last_err = None
                break
            except InterruptedError:
                raise
            except Exception as exc:
                last_err = exc
        if last_err is not None:
            raise RuntimeError(f"下载 llama.cpp Vulkan 引擎失败：{last_err}") from last_err

    target_dir = Path(sys.prefix) / "llama_vulkan"
    stage_dir = Path(sys.prefix) / ".llama_vulkan_staging"
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    if on_status:
        on_status("正在解压并校验 llama-server Vulkan/CPU 引擎…")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(stage_dir)
    if not (stage_dir / "llama-server.exe").is_file():
        # 兼容压缩包内带一层子目录的情况
        found = list(stage_dir.rglob("llama-server.exe"))
        if not found:
            shutil.rmtree(stage_dir, ignore_errors=True)
            raise RuntimeError("解压后的 llama.cpp 压缩包中未找到 llama-server.exe")
        inner = found[0].parent
        shutil.rmtree(target_dir, ignore_errors=True)
        shutil.move(str(inner), str(target_dir))
        shutil.rmtree(stage_dir, ignore_errors=True)
    else:
        shutil.rmtree(target_dir, ignore_errors=True)
        shutil.move(str(stage_dir), str(target_dir))
    exe = target_dir / "llama-server.exe"
    if not exe.is_file():
        raise RuntimeError("llama-server.exe 部署后未找到")
    return exe

_HREF_RE = re.compile(r'href\s*=\s*["\']([^"\']+)["\']', re.IGNORECASE)
_PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")


def _resource_root() -> Path:
    return Path(__file__).resolve().parent


def requirement_pins(profile: str = "full") -> dict[str, str]:
    root = _resource_root()
    if profile == "base":
        files = [root / "requirements-base.txt"]
    elif profile == "sherpa":
        files = [root / "requirements-sherpa.txt"]
    elif profile == "qwen":
        files = [root / "requirements-qwen.txt"]
    elif profile == "core":
        files = [root / "requirements-base.txt", root / "requirements-sherpa.txt"]
    else:
        # full = 基础音频层 + Qwen 组（绝不混入未选中的 sherpa-onnx！）
        files = [root / "requirements-base.txt", root / "requirements-qwen.txt"]
    pins: dict[str, str] = {}
    for req_file in files:
        if not req_file.is_file():
            continue
        for raw in req_file.read_text(encoding="utf-8").splitlines():
            line = raw.split("#", 1)[0].strip()
            if not line or "==" not in line:
                continue
            name, ver = line.split("==", 1)
            pins[name.strip().lower()] = ver.strip()
    return pins


def _pkg_info(dist_name: str, expected_version: str = "") -> dict:
    try:
        version = importlib.metadata.version(dist_name)
        installed = True
    except importlib.metadata.PackageNotFoundError:
        version = ""
        installed = False
    mod_map = {
        "sherpa-onnx": "sherpa_onnx",
        "sherpa-onnx-core": None,
        "qwen-asr": "qwen_asr",
    }
    mod_name = mod_map.get(dist_name, dist_name.replace("-", "_"))
    importable: bool | None = None
    if mod_name is not None:
        importable = bool(installed and importlib.util.find_spec(mod_name) is not None)
    base_ver = version.split("+", 1)[0] if version else ""
    version_matches = (not expected_version) or (base_ver == expected_version)
    return {
        "name": dist_name,
        "installed": installed,
        "version": version,
        "expectedVersion": expected_version,
        "versionMatches": version_matches,
        "importable": importable,
        "verified": bool(installed and importable is not False),
    }


def _torch_cuda_build_installed() -> str:
    try:
        ver = importlib.metadata.version("torch")
    except importlib.metadata.PackageNotFoundError:
        return ""
    if "+cu" in ver:
        return ver.split("+cu", 1)[1]
    return ""


def _torch_distribution_installed() -> bool:
    try:
        importlib.metadata.version("torch")
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


def _probe_nvidia_smi() -> tuple[str, float]:
    """零依赖探测本机 NVIDIA 显卡型号与显存（GiB），即使未安装 PyTorch 也能准确给出硬件推荐。"""
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=4, creationflags=creationflags,
        )
        if completed.returncode != 0 or not completed.stdout.strip():
            return "", 0.0
        first = completed.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        if len(parts) >= 2:
            name = parts[0]
            mem_mib = float(parts[1])
            return name, round(mem_mib / 1024.0, 2)
    except Exception:
        pass
    return "", 0.0


def _probe_gpu_safe() -> dict:
    hw_name, hw_vram = _probe_nvidia_smi()
    if importlib.util.find_spec("torch") is None:
        return {
            "installed": False,
            "version": "",
            "cudaBuild": "",
            "cudaAvailable": False,
            "hardwareDetected": bool(hw_name),
            "name": hw_name,
            "vramGiB": hw_vram,
        }
    cuda_build = _torch_cuda_build_installed()
    try:
        ver = importlib.metadata.version("torch")
    except Exception:
        ver = ""
    if not cuda_build:
        return {
            "installed": True,
            "version": ver,
            "cudaBuild": "",
            "cudaAvailable": False,
            "hardwareDetected": bool(hw_name),
            "name": hw_name,
            "vramGiB": hw_vram,
        }
    try:
        try:
            import numpy  # noqa: F401  # 防止 Windows 上 torch._C 嵌套导入 numpy._core._multiarray_umath 死锁
        except ImportError:
            pass
        import torch
        avail = bool(torch.cuda.is_available())
        if avail:
            props = torch.cuda.get_device_properties(0)
            return {
                "installed": True,
                "version": str(torch.__version__),
                "cudaBuild": str(torch.version.cuda or cuda_build),
                "cudaAvailable": True,
                "hardwareDetected": True,
                "name": str(props.name),
                "vramGiB": round(props.total_memory / (1024 ** 3), 2),
            }
    except Exception:
        pass
    return {
        "installed": True,
        "version": ver,
        "cudaBuild": cuda_build,
        "cudaAvailable": False,
        "hardwareDetected": bool(hw_name),
        "name": hw_name,
        "vramGiB": hw_vram,
    }


def cache_usage_bytes(cache_dir: Path = DEFAULT_WHEEL_CACHE) -> int:
    """统计本地 wheel 安装缓存占用字节数。"""
    root = Path(cache_dir)
    if not root.is_dir():
        return 0
    total = 0
    for item in root.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:
                pass
    return total


def clear_wheel_cache(cache_dir: Path = DEFAULT_WHEEL_CACHE) -> dict:
    """清理本地 wheel-cache 安装缓存，释放硬盘空间。"""
    root = Path(cache_dir)
    freed = 0
    removed = 0
    if root.is_dir():
        for item in list(root.rglob("*")):
            if item.is_file():
                try:
                    sz = item.stat().st_size
                    item.unlink(missing_ok=True)
                    freed += sz
                    removed += 1
                except OSError:
                    pass
    return {"freedBytes": freed, "removedFiles": removed}


def recommend_tiers_for_hardware(rt_status: dict | None, models_info: dict | None = None) -> dict:
    """根据本机 GPU 显存（支持无 PyTorch 时由 nvidia-smi 探测）与磁盘空间自动推荐勾选的模型档位。"""
    rt = rt_status or {}
    gpu = rt.get("gpu") or {}
    vram = float(gpu.get("vramGiB") or 0.0)
    cuda_ok = bool(gpu.get("cudaAvailable")) or bool(gpu.get("hardwareDetected"))
    disk_free = float(rt.get("diskFreeGiB") or 0.0)
    rt_note = "" if gpu.get("cudaAvailable") else "（部署时将自动安装完整 CUDA 运行库）"

    if cuda_ok and vram >= 3.5:
        tiers = ["high_gguf"]
        reason = f"检测到 {gpu.get('name') or '独立显卡'}（{vram:.1f} GiB 显存），硬件推荐勾选 Qwen3-ASR 1.7B Q8_0 GGUF（免装 3 GB PyTorch，Vulkan 加速极速高精）。"
    elif cuda_ok and vram >= 1.5:
        tiers = ["medium_gguf"]
        reason = f"检测到 {gpu.get('name') or '独立显卡'}（{vram:.1f} GiB 显存），硬件推荐勾选 Qwen3-ASR 0.6B Q8_0 GGUF（免装 PyTorch，Vulkan 轻量流畅）。"
    else:
        tiers = ["low", "vad_neural"]
        reason = "未检测到独立显卡，硬件推荐勾选轻量档（SenseVoiceSmall Q8）与 2.2 MB 神经网络 VAD（纯 CPU 流畅且免装重型运行库）。"

    models = models_info or {}
    est_bytes = sum(int((models.get(t) or {}).get("totalBytes") or 0) for t in tiers if not (models.get(t) or {}).get("valid"))
    if any(TIER_RUNTIME_KIND.get(t) == "qwen" for t in tiers) and not rt.get("fullReady"):
        est_bytes += int(3.0 * (1024 ** 3))
    if any(TIER_RUNTIME_KIND.get(t) == "llama" for t in tiers) and not rt.get("llamaReady"):
        est_bytes += int(32 * (1024 ** 2))
    if any(TIER_RUNTIME_KIND.get(t) in {"sensevoice", "firered", "sherpa"} for t in tiers) and not rt.get("coreReady"):
        est_bytes += int(0.05 * (1024 ** 3))

    need_gib = est_bytes / (1024 ** 3)
    enough_disk = (disk_free <= 0) or (disk_free >= need_gib + 1.0)
    return {
        "tiers": tiers,
        "reason": reason,
        "estimatedBytes": est_bytes,
        "diskFreeGiB": disk_free,
        "enoughDisk": enough_disk,
    }


def runtime_status(wheel_cache_dir: Path = DEFAULT_WHEEL_CACHE) -> dict:
    pins = {
        **requirement_pins("base"),
        **requirement_pins("sherpa"),
        **requirement_pins("qwen"),
    }
    all_pkgs = (*BASE_PACKAGES, *SHERPA_PACKAGES, *QWEN_PACKAGES)
    pkgs = {name: _pkg_info(name, pins.get(name, "")) for name in all_pkgs}
    gpu = _probe_gpu_safe()
    base_ready = all(pkgs[name]["verified"] for name in BASE_PACKAGES)
    sherpa_ready = base_ready and all(pkgs[name]["verified"] for name in SHERPA_PACKAGES)
    llama_exe = find_llama_server()
    llama_ready = base_ready and (llama_exe is not None)
    qwen_ready = base_ready and all(pkgs[name]["verified"] for name in QWEN_PACKAGES)
    disk = shutil.disk_usage(Path(sys.prefix))
    base = {
        "python": sys.executable,
        "pythonVersion": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "pythonBits": struct.calcsize("P") * 8,
        "baseReady": base_ready,
        "sherpaReady": sherpa_ready,
        "coreReady": sherpa_ready,
        "llamaReady": llama_ready,
        "llamaServerPath": str(llama_exe or ""),
        "qwenReady": qwen_ready,
        "fullReady": qwen_ready,
        "cudaReady": bool(qwen_ready and gpu["cudaAvailable"]),
        "gpu": gpu,
        "diskFreeGiB": round(disk.free / (1024 ** 3), 2),
        "wheelCacheBytes": cache_usage_bytes(wheel_cache_dir),
        "packages": pkgs,
        "sidecarDir": str(_resource_root()),
    }
    base["recommendation"] = recommend_tiers_for_hardware(base)
    return base


def _fetch_text(url: str, timeout: float, bypass_proxy: bool) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    if bypass_proxy:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def resolve_torch_cuda_wheel_url(
    *,
    torch_version: str,
    cuda_tag: str = CUDA_TAG,
    index_url: str = CUDA_INDEX_URL,
    py_tag: str | None = None,
    timeout: float = 20.0,
    bypass_proxy: bool = False,
) -> tuple[str, str, str]:
    """从 PEP 503 或静态目录索引解析当前 Python 对应的 CUDA wheel 链接，返回 (url, filename, sha256)。"""
    tag = py_tag or f"cp{sys.version_info.major}{sys.version_info.minor}"
    expected_prefix = f"torch-{torch_version}+{cuda_tag}-{tag}-{tag}-win_amd64.whl"
    encoded_prefix = f"torch-{torch_version}%2B{cuda_tag}-{tag}-{tag}-win_amd64.whl"

    base = index_url.rstrip("/")
    candidate_pages = [base + "/torch/", base + "/"]
    last_err: Exception | None = None

    for page_url in candidate_pages:
        try:
            body = _fetch_text(page_url, timeout=timeout, bypass_proxy=bypass_proxy)
        except Exception as exc:
            last_err = exc
            continue
        for raw_href in _HREF_RE.findall(body):
            href = html.unescape(raw_href)
            url_part, _, frag = href.partition("#")
            filename = urllib.parse.unquote(url_part.rsplit("/", 1)[-1])
            if filename.lower() == expected_prefix.lower() or url_part.rsplit("/", 1)[-1].lower() == encoded_prefix.lower():
                full_url = urllib.parse.urljoin(page_url, url_part)
                sha256 = ""
                if frag.lower().startswith("sha256="):
                    sha256 = frag.split("=", 1)[1].strip()
                return full_url, filename, sha256

    raise RuntimeError(f"在 {index_url} 未找到适配当前 Python ({tag} win_amd64) 的 {expected_prefix}" + (f"（{last_err}）" if last_err else ""))


def _cuda_index_candidates(mirror: str, explicit_cuda_index: str | None) -> list[tuple[str, bool]]:
    if explicit_cuda_index:
        return [(explicit_cuda_index, False)]
    if mirror == "cn_direct":
        return [
            *( (u, True) for u in CN_CUDA_INDEXES ),
            (CUDA_INDEX_URL, False),
        ]
    if mirror == "official":
        return [(CUDA_INDEX_URL, False)]
    # auto：优先官方前也允许国内镜像兜底
    return [
        (CN_CUDA_INDEXES[0], False),
        (CUDA_INDEX_URL, False),
    ]


def _ensure_torch_wheel(
    torch_version: str,
    *,
    cache_dir: Path = DEFAULT_WHEEL_CACHE,
    index_url: str | None = None,
    mirror: str = "cn_direct",
    cuda_tag: str = CUDA_TAG,
    on_status: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> Path:
    """使用 8 线程分片断点续传下载器获取 CUDA Torch wheel 并缓存到本地（cn_direct 优先国内直连省代理费）。"""
    candidates = _cuda_index_candidates(mirror, index_url)
    last_err: Exception | None = None

    for idx_url, bypass in candidates:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("下载已取消")
        route_note = "（国内直连，免代理）" if bypass else ""
        if on_status:
            on_status(f"正在从 {idx_url} 解析 CUDA {cuda_tag} 版 PyTorch {torch_version}{route_note}…")
        try:
            url, filename, expected_sha = resolve_torch_cuda_wheel_url(
                torch_version=torch_version, cuda_tag=cuda_tag, index_url=idx_url, bypass_proxy=bypass,
            )
            target = Path(cache_dir) / filename
            last_pct = [-1]

            def on_progress(done: int, total: int) -> None:
                if total <= 0:
                    return
                pct = int(round((done / total) * 100))
                if pct != last_pct[0] and (pct % 2 == 0 or pct == 100):
                    last_pct[0] = pct
                    if on_status:
                        mb_done = done / (1024 * 1024)
                        mb_tot = total / (1024 * 1024)
                        on_status(f"正在高速下载 CUDA PyTorch（{filename}）：{pct}%（{mb_done:.1f} / {mb_tot:.1f} MiB）")

            if on_status:
                on_status(f"开始高速断点续传下载 {filename}{route_note}…")
            return download_parallel(
                url, target,
                expected_sha256=expected_sha,
                workers=8,
                bypass_proxy=bypass,
                cancel_event=cancel_event,
                on_progress=on_progress,
            )
        except InterruptedError:
            raise
        except Exception as exc:
            last_err = exc
            if on_status:
                on_status(f"镜像 {idx_url} 不可用，尝试下一个源：{exc}")

    raise RuntimeError(f"所有 PyTorch CUDA 镜像均下载失败：{last_err}")


def _format_pip_line_cn(raw: str) -> str:
    """将 pip 输出转化为清晰中文动作描述（正在解析/正在下载/正在安装）。"""
    txt = (raw or "").strip()
    if not txt:
        return ""
    if txt.startswith("Collecting "):
        return f"正在解析依赖：{txt[len('Collecting '):].strip()[:120]}"
    if txt.startswith("Downloading "):
        return f"正在下载依赖包：{txt[len('Downloading '):].strip()[:120]}"
    if txt.startswith("Using cached "):
        return f"正在复用本地缓存包：{txt[len('Using cached '):].strip()[:120]}"
    if txt.startswith("Processing "):
        return f"正在读取本地 wheel：{Path(txt[len('Processing '):].strip()).name}"
    if txt.startswith("Installing collected packages:"):
        return f"正在安装依赖包：{txt.split(':', 1)[1].strip()[:120]}"
    if txt.startswith("Successfully installed "):
        return f"已安装完成：{txt[len('Successfully installed '):].strip()[:120]}"
    if txt.startswith("Building wheel for "):
        return f"正在构建扩展包：{txt[len('Building wheel for '):].strip()[:120]}"
    return txt[:160]


def _pip_install(
    arguments: list[str],
    on_status: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    *,
    mirror: str = "cn_direct",
    stage_label: str = "",
) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("依赖安装已取消")
    extra_args: list[str] = []
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PIP_PROGRESS_BAR"] = "off"
    if mirror == "cn_direct":
        extra_args = ["-i", CN_PYPI_INDEX, "--trusted-host", CN_PYPI_HOST]
        # 清空代理环境变量，使国内清华源 100% 直连，不消耗代理流量！
        for key in _PROXY_ENV_KEYS:
            env.pop(key, None)

    cmd = [
        sys.executable, "-u", "-m", "pip", "install",
        "--disable-pip-version-check", "--no-warn-script-location", "--progress-bar", "off",
        *extra_args, *arguments,
    ]
    if on_status:
        route_note = "（清华国内直连）" if mirror == "cn_direct" else ""
        label = stage_label or "运行库依赖"
        on_status(f"正在准备安装{label}{route_note}…")
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    # 关键修复：必须传 stdin=subprocess.DEVNULL！
    # 否则在 Windows 上子进程继承 Sidecar 正在 ReadFile 阻塞的同步 stdin 管道，会导致 pip 在 0.03s CPU 处内核死锁！
    proc = subprocess.Popen(
        cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=env, creationflags=creationflags,
    )
    try:
        assert proc.stdout is not None
        step_pct = 5
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                raise InterruptedError("依赖安装已取消")
            text = _format_pip_line_cn(line)
            if text and on_status:
                if text.startswith(("正在解析依赖：", "正在下载依赖包：", "正在复用本地缓存包：", "正在读取本地 wheel：")):
                    step_pct = min(75, step_pct + 7)
                    on_status(f"{text}（{step_pct}%）")
                elif text.startswith("正在安装依赖包："):
                    step_pct = max(step_pct, 85)
                    on_status(f"{text}（{step_pct}%）")
                elif text.startswith("已安装完成："):
                    on_status(f"{text}（100%）")
                else:
                    on_status(text)
        code = proc.wait()
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("依赖安装已取消")
        if code != 0:
            raise RuntimeError(f"pip 安装失败（退出码 {code}）")
    finally:
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass


def _fresh_status() -> dict:
    """在独立子进程里重新检测运行环境，避免当前进程旧 import 缓存误报。"""
    main_script = _resource_root() / "main.py"
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    completed = subprocess.run(
        [sys.executable, str(main_script), "--mode", "runtime-info"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30, creationflags=creationflags,
    )
    if completed.returncode == 0 and completed.stdout.strip():
        return json.loads(completed.stdout.strip().splitlines()[-1])
    return runtime_status()


def install_profile(
    profile: str,
    on_status: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    *,
    mirror: str = "cn_direct",
    wheel_cache_dir: Path = DEFAULT_WHEEL_CACHE,
    cuda_index_url: str | None = None,
) -> dict:
    """按严格最小单元安装依赖：base / sherpa / qwen（兼容 core / full 别名）。"""
    root = _resource_root()
    if profile == "base":
        _pip_install(
            ["--prefer-binary", "-r", str(root / "requirements-base.txt")],
            on_status=on_status, cancel_event=cancel_event, mirror=mirror, stage_label="公共音频基础依赖（numpy / sounddevice / soxr）",
        )
        return _fresh_status()

    if profile == "sherpa":
        _pip_install(
            ["--prefer-binary", "-r", str(root / "requirements-sherpa.txt")],
            on_status=on_status, cancel_event=cancel_event, mirror=mirror, stage_label="ONNX 识别引擎（SenseVoice / FireRedASR）",
        )
        return _fresh_status()

    if profile == "llama":
        install_llama_vulkan(
            on_status=on_status, cancel_event=cancel_event, mirror=mirror, cache_dir=wheel_cache_dir,
        )
        return _fresh_status()

    if profile == "core":
        _pip_install(
            ["--prefer-binary", "-r", str(root / "requirements-core.txt")],
            on_status=on_status, cancel_event=cancel_event, mirror=mirror, stage_label="轻量核心依赖（SenseVoice / FireRedASR）",
        )
        return _fresh_status()

    if profile not in {"qwen", "full"}:
        raise ValueError(f"不支持的依赖档位：{profile}")

    # qwen 仅装 Qwen 组本身（假设 base 已安装）；full 装 base + qwen（绝不混入未选中的 sherpa-onnx）
    pins = requirement_pins("qwen" if profile == "qwen" else "full")
    torch_ver = pins.get("torch", "2.9.1")
    qwen_ver = pins.get("qwen-asr", "0.0.6")

    # 1. 先检查磁盘空间（完整 CUDA 依赖需要约 4.5 GiB）
    free_gib = shutil.disk_usage(Path(sys.prefix)).free / (1024 ** 3)
    if free_gib < 4.5:
        raise RuntimeError(f"当前 Python 所在盘可用空间不足（仅剩 {free_gib:.1f} GiB，完整 CUDA 依赖至少需要 4.5 GiB）")

    # 2. 先单独安装 qwen-asr（--no-deps），避免它顺带拉取 gradio/flask 或 CPU 版 torch
    _pip_install(
        ["--no-deps", f"qwen-asr=={qwen_ver}"],
        on_status=on_status, cancel_event=cancel_event, mirror=mirror, stage_label="qwen-asr 核心接口",
    )

    # 3. 如果尚未安装 CUDA 版 torch，先用 8 线程分片续传下载 CUDA wheel 再离线安装（并补齐 torch 小依赖）
    local_wheel: Path | None = None
    extra_idx = cuda_index_url or (CN_CUDA_INDEXES[0] if mirror == "cn_direct" else CUDA_INDEX_URL)
    if not _torch_cuda_build_installed():
        local_wheel = _ensure_torch_wheel(
            torch_ver, cache_dir=wheel_cache_dir, index_url=cuda_index_url, mirror=mirror,
            on_status=on_status, cancel_event=cancel_event,
        )
        if _torch_distribution_installed():
            _pip_install(
                ["--force-reinstall", "--no-deps", str(local_wheel)],
                on_status=on_status, cancel_event=cancel_event, mirror=mirror, stage_label="CUDA PyTorch 覆盖修复",
            )
        _pip_install(
            ["--prefer-binary", "--extra-index-url", extra_idx, str(local_wheel)],
            on_status=on_status, cancel_event=cancel_event, mirror=mirror, stage_label="CUDA PyTorch 及其基础依赖",
        )

    # 4. 安装该组其余固定依赖（排除 torch 与 qwen-asr，防止覆盖 CUDA torch，且绝不混入 sherpa）
    remaining = [f"{name}=={ver}" for name, ver in pins.items() if name not in {"torch", "qwen-asr"}]
    _pip_install(
        ["--prefer-binary", "--extra-index-url", extra_idx, *remaining],
        on_status=on_status, cancel_event=cancel_event, mirror=mirror, stage_label="Qwen3-ASR 其余核心依赖",
    )

    # 5. 独立子进程复核：若 CUDA torch 被间接降级成 CPU 版，用本地缓存 wheel 强制修复一次
    status = _fresh_status()
    if not status.get("gpu", {}).get("cudaBuild") and local_wheel is not None and local_wheel.is_file():
        if on_status:
            on_status("检测到 CUDA PyTorch 被覆盖，正在使用本地缓存 wheel 强制修复…")
        _pip_install(
            ["--force-reinstall", "--no-deps", str(local_wheel)],
            on_status=on_status, cancel_event=cancel_event, mirror=mirror, stage_label="CUDA PyTorch 本地修复",
        )
        status = _fresh_status()
    return status


def plan_smart_deployment(
    tiers: list[str] | tuple[str, ...],
    rt_status: dict | None,
    models_info: dict | None,
) -> dict:
    """根据用户多选的模型档位，按 3 个正交单元（base / sherpa / qwen）严格计算最小依赖并集。"""
    wanted = {str(t).strip().lower() for t in (tiers or [])}
    selected = [t for t in TIER_ORDER if t in wanted]
    rt = rt_status or {}
    models = models_info or {}

    if not selected:
        return {
            "selectedTiers": [],
            "runtimeProfile": None,
            "runtimeProfiles": [],
            "missingModels": [],
            "alreadyReadyModels": [],
            "totalModelBytes": 0,
            "estimatedTotalBytes": 0,
            "diskFreeGiB": float(rt.get("diskFreeGiB") or 0.0),
            "enoughDisk": True,
            "nothingToDo": True,
            "summary": "请先至少勾选一个需要使用的识别模型。",
        }

    needs_sherpa = any(TIER_RUNTIME_KIND[t] in {"sensevoice", "firered", "sherpa"} for t in selected)
    needs_llama = any(TIER_RUNTIME_KIND[t] == "llama" for t in selected)
    needs_qwen = any(TIER_RUNTIME_KIND[t] == "qwen" for t in selected)

    base_ok = bool(rt.get("baseReady") or rt.get("sherpaReady") or rt.get("coreReady") or rt.get("llamaReady") or rt.get("qwenReady") or rt.get("fullReady"))
    sherpa_ok = bool(rt.get("sherpaReady") if "sherpaReady" in rt else rt.get("coreReady"))
    llama_ok = bool(rt.get("llamaReady"))
    qwen_ok = bool(rt.get("qwenReady") if "qwenReady" in rt else rt.get("fullReady"))

    runtime_profiles: list[str] = []
    est_rt_bytes = 0
    if not base_ok:
        runtime_profiles.append("base")
        est_rt_bytes += int(0.02 * (1024 ** 3))
    if needs_sherpa and not sherpa_ok:
        runtime_profiles.append("sherpa")
        est_rt_bytes += int(0.03 * (1024 ** 3))
    if needs_llama and not llama_ok:
        runtime_profiles.append("llama")
        est_rt_bytes += int(32 * (1024 ** 2))
    if needs_qwen and not qwen_ok:
        runtime_profiles.append("qwen")
        est_rt_bytes += int(3.0 * (1024 ** 3))

    missing_models = [t for t in selected if not (models.get(t) or {}).get("valid")]
    ready_models = [t for t in selected if t not in missing_models]
    total_model_bytes = sum(int((models.get(t) or {}).get("totalBytes") or 0) for t in missing_models)
    est_total = total_model_bytes + est_rt_bytes
    disk_free = float(rt.get("diskFreeGiB") or 0.0)
    enough_disk = (disk_free <= 0) or (disk_free >= (est_total / (1024 ** 3)) + 0.8)

    names = "、".join(TIER_DISPLAY_SHORT[t] for t in selected)
    parts: list[str] = []
    if "base" in runtime_profiles:
        parts.append("公共音频基础包（约 15 MB）")
    if "sherpa" in runtime_profiles:
        parts.append("ONNX 引擎（sherpa-onnx，约 21 MB）")
    if "llama" in runtime_profiles:
        parts.append("Vulkan/CPU 轻量引擎（llama.cpp，约 30 MB）")
    if "qwen" in runtime_profiles:
        parts.append("高速下载 CUDA Torch + Qwen3-ASR 引擎")

    if missing_models:
        mb = total_model_bytes / (1024 * 1024)
        size_str = f"{mb / 1024:.2f} GB" if mb >= 1024 else f"{mb:.0f} MB"
        miss_names = "、".join(TIER_DISPLAY_SHORT[t] for t in missing_models)
        parts.append(f"高速下载 {miss_names}（约 {size_str}）")

    if not parts:
        summary = f"已选 {names}：所需最小运行库与模型文件均已就绪，无需重复下载。"
    else:
        tot_gb = est_total / (1024 ** 3)
        tot_note = f"预计总下载约 {tot_gb:.2f} GB" if tot_gb >= 1.0 else f"预计总下载约 {est_total / (1024 ** 2):.0f} MB"
        disk_note = f"，磁盘可用 {disk_free:.1f} GiB" if disk_free > 0 else ""
        warn = "（注意：可用空间偏紧！）" if not enough_disk else ""
        summary = f"已选 {names} → 仅安装所需最小项：{'；'.join(parts)}（{tot_note}{disk_note}）{warn}。"

    primary_profile = runtime_profiles[0] if runtime_profiles else None
    return {
        "selectedTiers": selected,
        "runtimeProfile": primary_profile,
        "runtimeProfiles": runtime_profiles,
        "missingModels": missing_models,
        "alreadyReadyModels": ready_models,
        "totalModelBytes": total_model_bytes,
        "estimatedTotalBytes": est_total,
        "diskFreeGiB": disk_free,
        "enoughDisk": enough_disk,
        "nothingToDo": (not runtime_profiles and not missing_models),
        "summary": summary,
    }
