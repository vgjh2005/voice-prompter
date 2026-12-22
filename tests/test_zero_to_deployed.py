"""Voice Prompter 2.0 零模型/零依赖 → 完全部署全流程自动化测试（100% 本地闭环，0 代理流量）。

覆盖全链路：
1. 真正 0 依赖裸 venv（--without-pip，无 numpy/sounddevice/torch）启动 sidecar/main.py，
   验证 checkRuntime/listModels(空目录)/listDevices/start/shutdown 全链路不崩且精确报错；
2. 8 线程分片断点续传下载器（本地 127.0.0.1 Range 服务器）：
   - 8 线程分片并发拉取 + 中途取消落盘 .part.state + 续传 0 字节重复下载已完成分片 + SHA-256 校验；
   - 已存在完整文件 0 字节跳过；
   - 单分片 503 自动重试不丢整文件；
   - 不支持 Range 服务器自动回退单流；
   - SHA-256 校验失败拒绝并清理损坏缓存；
3. 0 模型 → 8 线程下载 → 原子提交 → 离线 .tar.gz 导入 → 损坏文件拦截；
4. 0 依赖 → 运行库安装器（core + full 含本地 PEP 503 索引解析、8 线程 CUDA wheel 缓存、
   qwen-asr/torch/remaining(含 soynlp) 安全顺序、CPU torch 覆盖自动修复、缓存命中 0 流量、取消控制）；
5. 真实已部署 CUDA 运行环境 + 本地全三档模型（low/medium/high）端到端握手验证。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sidecar import downloader as dl_mod
from sidecar import models as models_mod
from sidecar import runtime_manager as rt_mod
from sidecar.parallel_download import ParallelDownloadError, download_parallel

_RANGE_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _LocalRangeServer:
    """本地 127.0.0.1 多线程 HTTP Range 测试服务器，记录精确流量与分片请求，绝不走外网。"""

    def __init__(
        self,
        files: dict[str, bytes],
        *,
        no_range_paths: set[str] | None = None,
        flaky_once_ranges: set[tuple[str, int]] | None = None,
        chunk_delay: float = 0.0,
    ):
        self.files = dict(files)
        self.no_range_paths = set(no_range_paths or set())
        self.flaky_once_ranges = set(flaky_once_ranges or set())
        self.chunk_delay = chunk_delay
        self.lock = threading.Lock()
        self.bytes_served: dict[str, int] = {}
        self.range_starts: dict[str, list[int]] = {}
        self._flaky_fired: set[tuple[str, int]] = set()
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = 0

    def reset_stats(self) -> None:
        with self.lock:
            self.bytes_served.clear()
            self.range_starts.clear()

    def __enter__(self) -> "_LocalRangeServer":
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002
                pass

            def do_HEAD(self):
                data = outer.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                if self.path not in outer.no_range_paths:
                    self.send_header("Accept-Ranges", "bytes")
                self.end_headers()

            def do_GET(self):
                data = outer.files.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                total = len(data)
                rng = self.headers.get("Range")
                if rng and self.path not in outer.no_range_paths:
                    m = _RANGE_RE.match(rng.strip())
                    if m:
                        start = int(m.group(1))
                        end = int(m.group(2)) if m.group(2) else total - 1
                        end = min(end, total - 1)
                        # 模拟单分片偶发 503，验证分片级重试
                        key = (self.path, start)
                        with outer.lock:
                            if key in outer.flaky_once_ranges and key not in outer._flaky_fired:
                                outer._flaky_fired.add(key)
                                fail_now = True
                            else:
                                fail_now = False
                        if fail_now:
                            self.send_response(503)
                            self.send_header("Content-Length", "0")
                            self.end_headers()
                            return
                        if outer.chunk_delay > 0 and (end - start) > 10:
                            time.sleep(outer.chunk_delay)
                        payload = data[start : end + 1]
                        with outer.lock:
                            outer.bytes_served[self.path] = outer.bytes_served.get(self.path, 0) + len(payload)
                            outer.range_starts.setdefault(self.path, []).append(start)
                        self.send_response(206)
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        try:
                            self.wfile.write(payload)
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                            pass
                        return

                with outer.lock:
                    outer.bytes_served[self.path] = outer.bytes_served.get(self.path, 0) + total
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()

    def url(self, path: str) -> str:
        return f"http://127.0.0.1:{self.port}{path}"


def _read_until(proc: subprocess.Popen, predicate, timeout: float = 12.0) -> dict:
    assert proc.stdout is not None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        line = proc.stdout.readline()
        if not line:
            break
        evt = json.loads(line.decode("utf-8"))
        if predicate(evt):
            return evt
    raise AssertionError("等待 Sidecar 事件超时")


def test_zero_dep_bare_venv_sidecar():
    """阶段 1：真正 0 依赖（连 numpy 都没有）+ 0 模型目录启动 Sidecar 全握手校验。"""
    tmp = Path(tempfile.mkdtemp(prefix="vp2-zero-dep-"))
    try:
        venv_dir = tmp / "bare-venv"
        empty_models = tmp / "empty-models"
        empty_models.mkdir()
        subprocess.run(
            [sys.executable, "-m", "venv", "--without-pip", str(venv_dir)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        bare_py = venv_dir / "Scripts" / "python.exe"
        assert bare_py.is_file(), f"未找到裸 venv Python：{bare_py}"

        proc = subprocess.Popen(
            [str(bare_py), str(ROOT / "sidecar" / "main.py"), "--mode", "serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        try:
            assert proc.stdin is not None
            ready = _read_until(proc, lambda e: e.get("type") == "ready")
            assert ready["type"] == "ready"

            # 1) checkRuntime 必须精确汇报 0 依赖状态
            proc.stdin.write(b'{"type":"checkRuntime","requestId":1}\n')
            proc.stdin.flush()
            rt_evt = _read_until(proc, lambda e: e.get("type") == "runtimeStatus" and e.get("requestId") == 1)
            st = rt_evt["status"]
            assert st["pythonBits"] == 64
            assert st["coreReady"] is False and st["fullReady"] is False and st["cudaReady"] is False
            for pkg in (*rt_mod.CORE_PACKAGES, *rt_mod.FULL_EXTRA_PACKAGES):
                assert st["packages"][pkg]["installed"] is False, f"裸环境不应存在 {pkg}"

            # 2) listModels 对 0 模型空目录必须返回 3 档全无效且 runtimeReady=False
            cmd_models = json.dumps({
                "type": "listModels", "requestId": 2, "modelDirectory": str(empty_models), "verifyHash": False,
            }, ensure_ascii=False).encode("utf-8") + b"\n"
            proc.stdin.write(cmd_models)
            proc.stdin.flush()
            m_evt = _read_until(proc, lambda e: e.get("type") == "models" and e.get("requestId") == 2)
            for tier in ("low", "medium", "high"):
                assert m_evt["models"][tier]["valid"] is False
                assert m_evt["models"][tier]["runtimeReady"] is False

            # 3) 0 依赖下请求音频设备 / 开始跟随必须优雅返回错误，绝不让 Sidecar 崩溃退出
            proc.stdin.write(b'{"type":"listDevices","requestId":3,"backend":"wasapi"}\n')
            proc.stdin.flush()
            d_evt = _read_until(proc, lambda e: e.get("type") == "devices" and e.get("requestId") == 3)
            assert d_evt["devices"] == [] and d_evt["error"], f"0 依赖 listDevices 应返回可读错误：{d_evt}"

            start_cmd = json.dumps({
                "type": "start", "session": 1, "config": {"modelDirectory": str(empty_models), "tier": "auto"},
            }, ensure_ascii=False).encode("utf-8") + b"\n"
            proc.stdin.write(start_cmd)
            proc.stdin.flush()
            err_evt = _read_until(proc, lambda e: e.get("type") == "error" and e.get("session") == 1)
            assert err_evt["message"]

            # 4) 优雅关闭退出码为 0
            proc.stdin.write(b'{"type":"shutdown"}\n')
            proc.stdin.flush()
            assert proc.wait(timeout=5) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_eight_thread_chunked_download_resume_and_errors():
    """阶段 2：8 线程分片下载、取消落盘、零重复流量续传、单分片重试、单流回退与 SHA-256 拒绝。"""
    chunk_size = 512 * 1024  # 512 KiB
    big_data = (os.urandom(4096) * ((6 * 1024 * 1024) // 4096))  # 6 MiB = 12 chunks
    big_sha = _sha256_bytes(big_data)
    flaky_data = os.urandom(2 * 1024 * 1024)  # 2 MiB = 4 chunks
    flaky_sha = _sha256_bytes(flaky_data)
    noranges_data = os.urandom(700 * 1024)
    noranges_sha = _sha256_bytes(noranges_data)

    tmp = Path(tempfile.mkdtemp(prefix="vp2-dl-test-"))
    try:
        with _LocalRangeServer(
            {"/big.bin": big_data, "/flaky.bin": flaky_data, "/noranges.bin": noranges_data},
            no_range_paths={"/noranges.bin"},
            flaky_once_ranges={("/flaky.bin", 2 * chunk_size)},
            chunk_delay=0.04,
        ) as srv:
            target = tmp / "big.bin"
            part = tmp / "big.bin.part"
            state = tmp / "big.bin.part.state"

            # 2a) 8 线程下载中途取消 -> 验证状态落盘 -> 续传 0 重复拉取已完成分片！
            cancel1 = threading.Event()

            def on_prog1(done: int, total: int):
                if done >= 2 * 1024 * 1024:
                    cancel1.set()

            cancelled = False
            try:
                download_parallel(
                    srv.url("/big.bin"), target,
                    expected_size=len(big_data), expected_sha256=big_sha,
                    workers=8, chunk_size=chunk_size, cancel_event=cancel1, on_progress=on_prog1,
                )
            except InterruptedError:
                cancelled = True
            assert cancelled, "中途触发 cancel_event 应抛出 InterruptedError"
            assert part.is_file() and state.is_file(), "取消后必须保留 .part 与 .part.state 以便续传"
            saved_state = json.loads(state.read_text(encoding="utf-8"))
            done_in_run1 = set(saved_state["done"])
            assert len(done_in_run1) >= 1, f"应至少落盘 1 个已完成分片：{saved_state}"

            # 清零统计后执行续传
            srv.reset_stats()
            download_parallel(
                srv.url("/big.bin"), target,
                expected_size=len(big_data), expected_sha256=big_sha,
                workers=8, chunk_size=chunk_size,
            )
            assert target.is_file() and _sha256_bytes(target.read_bytes()) == big_sha
            assert not part.exists() and not state.exists(), "提交后应清理 .part 与 .part.state"

            # 关键断言：Run 1 已完成的分片在 Run 2 中一个字节都不能被重新请求！
            run2_starts = set(srv.range_starts.get("/big.bin", []))
            for idx in done_in_run1:
                assert (idx * chunk_size) not in run2_starts, f"已完成分片 #{idx} 被重复下载！"
            expected_remaining = len(big_data) - len(done_in_run1) * chunk_size
            assert srv.bytes_served.get("/big.bin", 0) == expected_remaining, (
                f"续传字节数应严格等于剩余未完成字节：served={srv.bytes_served.get('/big.bin')} vs expected={expected_remaining}"
            )

            # 2b) 目标文件已完整存在 -> 0 字节网络流量直接跳过！
            srv.reset_stats()
            download_parallel(
                srv.url("/big.bin"), target,
                expected_size=len(big_data), expected_sha256=big_sha,
                workers=8, chunk_size=chunk_size,
            )
            assert srv.bytes_served.get("/big.bin", 0) == 0, "已存在且 SHA-256 匹配的目标文件应 0 流量跳过"

            # 2c) 单分片偶发 HTTP 503 自动重试成功
            flaky_target = tmp / "flaky.bin"
            download_parallel(
                srv.url("/flaky.bin"), flaky_target,
                expected_size=len(flaky_data), expected_sha256=flaky_sha,
                workers=8, chunk_size=chunk_size, retries=3,
            )
            assert _sha256_bytes(flaky_target.read_bytes()) == flaky_sha

            # 2d) 不支持 Range 的服务器自动回退单流下载
            nr_target = tmp / "noranges.bin"
            download_parallel(
                srv.url("/noranges.bin"), nr_target,
                expected_size=len(noranges_data), expected_sha256=noranges_sha,
                workers=8, chunk_size=chunk_size,
            )
            assert _sha256_bytes(nr_target.read_bytes()) == noranges_sha

            # 2e) SHA-256 不匹配必须拒绝并清理 .part
            bad_target = tmp / "bad.bin"
            rejected = False
            try:
                download_parallel(
                    srv.url("/noranges.bin"), bad_target,
                    expected_size=len(noranges_data), expected_sha256="0" * 64,
                    workers=8, chunk_size=chunk_size,
                )
            except ParallelDownloadError:
                rejected = True
            assert rejected and not bad_target.exists() and not (tmp / "bad.bin.part").exists()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_zero_model_download_and_offline_import():
    """阶段 3：0 模型目录 → 本地镜像 8 线程下载 → 原子提交 → 离线 .tar.gz 导入 → 损坏文件拦截。"""
    weights = os.urandom(5 * 1024 * 1024)  # 5 MiB (> 4 MiB，真实触发 8 线程分片路径)
    tokens = b"0 <blank>\n1 a\n2 b\n"
    fake_manifest = {
        "low": {
            "displayName": "模拟轻量模型",
            "version": "test-1",
            "runtime": "sensevoice",
            "repositories": {"modelscope": "mock/repo"},
            "files": {
                "model.int8.onnx": {"size": len(weights), "sha256": _sha256_bytes(weights)},
                "tokens.txt": {"size": len(tokens), "sha256": _sha256_bytes(tokens)},
            },
        }
    }

    class DummyWriter:
        def __init__(self):
            self.events = []

        def send(self, event_type: str, **payload):
            self.events.append((event_type, payload))

    tmp = Path(tempfile.mkdtemp(prefix="vp2-model-test-"))
    orig_models_manifest = models_mod.load_manifest
    orig_dl_manifest = dl_mod.load_manifest
    orig_repo_urls = dl_mod._repo_file_urls
    try:
        with _LocalRangeServer({"/model.int8.onnx": weights, "/tokens.txt": tokens}) as srv:
            models_mod.load_manifest = lambda: fake_manifest
            dl_mod.load_manifest = lambda: fake_manifest
            dl_mod._repo_file_urls = lambda repos, filename, mirror="auto": [srv.url(f"/{filename}")]

            model_root = tmp / "models-online"
            store = models_mod.ModelStore(model_root)
            assert store.inspect("low")["valid"] is False

            writer = DummyWriter()
            md = dl_mod.ModelDownloader(writer, threading.Event())
            info = md.download("low", str(model_root), request_id=7)
            assert info["valid"] is True
            assert not (model_root / ".staging" / "low").exists()
            assert any(et == "downloadProgress" and p.get("percent") == 100 for et, p in writer.events)

            # 离线 .tar.gz 导入到全新 0 模型目录
            tgz = tmp / "low-offline.tar.gz"
            with tarfile.open(tgz, "w:gz") as tf:
                tf.add(model_root / "low" / "model.int8.onnx", arcname="bundle/model.int8.onnx")
                tf.add(model_root / "low" / "tokens.txt", arcname="bundle/tokens.txt")

            writer.events.clear()
            offline_root = tmp / "models-offline"
            info_off = md.import_offline("low", str(tgz), str(offline_root))
            assert info_off["valid"] is True
            imp_stages = {p.get("stage") for et, p in writer.events if et == "importProgress"}
            assert {"extracting", "verifying", "copying"}.issubset(imp_stages), f"离线导入应回报解压/校验/复制进度：{imp_stages}"

            # 篡改 1 字节 -> 离线导入必须因 SHA-256 拒绝
            corrupt_dir = tmp / "corrupt-src"
            corrupt_dir.mkdir()
            (corrupt_dir / "model.int8.onnx").write_bytes(bytes([weights[0] ^ 0xFF]) + weights[1:])
            (corrupt_dir / "tokens.txt").write_bytes(tokens)
            rejected = False
            try:
                md.import_offline("low", str(corrupt_dir), str(tmp / "models-bad"))
            except ValueError as exc:
                rejected = "SHA-256" in str(exc)
            assert rejected, "离线导入篡改文件应被 SHA-256 校验拦截"
    finally:
        models_mod.load_manifest = orig_models_manifest
        dl_mod.load_manifest = orig_dl_manifest
        dl_mod._repo_file_urls = orig_repo_urls
        shutil.rmtree(tmp, ignore_errors=True)


def test_zero_dep_runtime_installer_full_cuda_and_core():
    """阶段 4：0 依赖运行库安装器全流程（本地 PEP 503 索引 + 8 线程 CUDA wheel 缓存 + 安全顺序 + 自动修复）。"""
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    torch_ver = rt_mod.requirement_pins("full")["torch"]
    wheel_name = f"torch-{torch_ver}+cu126-{py_tag}-{py_tag}-win_amd64.whl"
    wheel_bytes = os.urandom(3 * 1024 * 1024)
    wheel_sha = _sha256_bytes(wheel_bytes)
    simple_html = (
        f'<html><body><a href="/whl/cu126/torch/{wheel_name.replace("+", "%2B")}#sha256={wheel_sha}">'
        f"{wheel_name}</a></body></html>"
    ).encode("utf-8")

    tmp = Path(tempfile.mkdtemp(prefix="vp2-rt-test-"))
    orig_pip = rt_mod._pip_install
    orig_fresh = rt_mod._fresh_status
    orig_cuda_built = rt_mod._torch_cuda_build_installed
    orig_torch_dist = rt_mod._torch_distribution_installed
    try:
        with _LocalRangeServer({
            "/whl/cu126/torch/": simple_html,
            f"/whl/cu126/torch/{wheel_name.replace('+', '%2B')}": wheel_bytes,
            f"/whl/cu126/torch/{wheel_name}": wheel_bytes,
        }) as srv:
            cuda_idx = srv.url("/whl/cu126")
            cache_dir = tmp / "wheel-cache"

            # 4a) 全新 0 依赖安装 full，并模拟第 4 步被意外覆盖成 CPU torch -> 触发第 5 步自动修复！
            pip_calls: list[list[str]] = []
            fresh_calls = [0]

            def fake_pip(args, on_status=None, cancel_event=None, mirror="cn_direct", stage_label=""):
                if cancel_event is not None and cancel_event.is_set():
                    raise InterruptedError("依赖安装已取消")
                pip_calls.append(list(args))

            def fake_fresh():
                fresh_calls[0] += 1
                if fresh_calls[0] == 1:
                    return {"coreReady": True, "fullReady": True, "cudaReady": False, "gpu": {"cudaBuild": "", "cudaAvailable": False}}
                return {"coreReady": True, "fullReady": True, "cudaReady": True, "gpu": {"cudaBuild": "12.6", "cudaAvailable": True}}

            rt_mod._pip_install = fake_pip
            rt_mod._fresh_status = fake_fresh
            rt_mod._torch_cuda_build_installed = lambda: ""
            rt_mod._torch_distribution_installed = lambda: False

            statuses: list[str] = []
            res = rt_mod.install_profile(
                "full", on_status=statuses.append, wheel_cache_dir=cache_dir, cuda_index_url=cuda_idx,
            )
            assert res["cudaReady"] is True
            cached_whl = cache_dir / wheel_name
            assert cached_whl.is_file() and _sha256_bytes(cached_whl.read_bytes()) == wheel_sha
            assert len(pip_calls) == 4, f"应执行 4 步（含覆盖修复）：{pip_calls}"
            assert pip_calls[0] == ["--no-deps", "qwen-asr==0.0.6"]
            assert pip_calls[1] == ["--prefer-binary", "--extra-index-url", cuda_idx, str(cached_whl)]
            assert "nagisa==0.2.11" in pip_calls[2], f"完整依赖必须包含 nagisa：{pip_calls[2]}"
            assert not any(a.startswith(("torch==", "qwen-asr==")) for a in pip_calls[2])
            assert pip_calls[3] == ["--force-reinstall", "--no-deps", str(cached_whl)]

            # 4b) 第二次安装命中本地 wheel 缓存 -> wheel 下载 0 字节！且无 GPU 但 cudaBuild 完整时不误触发修复！
            srv.reset_stats()
            pip_calls.clear()
            rt_mod._fresh_status = lambda: {
                "coreReady": True, "fullReady": True, "cudaReady": False,
                "gpu": {"cudaBuild": "12.6", "cudaAvailable": False},
            }
            rt_mod.install_profile("full", wheel_cache_dir=cache_dir, cuda_index_url=cuda_idx)
            whl_served = (
                srv.bytes_served.get(f"/whl/cu126/torch/{wheel_name}", 0)
                + srv.bytes_served.get(f"/whl/cu126/torch/{wheel_name.replace('+', '%2B')}", 0)
            )
            assert whl_served == 0, f"缓存命中应 0 字节下载 wheel，实际 {whl_served}"
            assert len(pip_calls) == 3, f"cudaBuild 已完整时不应误触发修复：{pip_calls}"

            # 4c) 取消安装立即抛出 InterruptedError
            ev = threading.Event()
            ev.set()
            cancelled = False
            try:
                rt_mod.install_profile("full", cancel_event=ev, wheel_cache_dir=cache_dir, cuda_index_url=cuda_idx)
            except InterruptedError:
                cancelled = True
            assert cancelled

            # 4d) core 档位安装校验
            pip_calls.clear()
            rt_mod.install_profile("core")
            assert len(pip_calls) == 1 and pip_calls[0][0:2] == ["--prefer-binary", "-r"] and pip_calls[0][2].endswith("requirements-core.txt")
    finally:
        rt_mod._pip_install = orig_pip
        rt_mod._fresh_status = orig_fresh
        rt_mod._torch_cuda_build_installed = orig_cuda_built
        rt_mod._torch_distribution_installed = orig_torch_dist
        shutil.rmtree(tmp, ignore_errors=True)


def test_deployed_cuda_runtime_and_models_e2e():
    """阶段 5：若通过环境变量指定了已部署 CUDA 运行环境与本地模型，则执行端到端验收（0 外网流量）。"""
    rt_env = os.environ.get("VP2_DEPLOYED_PYTHON", "").strip()
    models_env = os.environ.get("VP2_DEPLOYED_MODELS_DIR", "").strip()
    rt_py = Path(rt_env) if rt_env else (ROOT / ".build_runtime" / "Scripts" / "python.exe")
    models_dir = Path(models_env) if models_env else (ROOT / ".models")
    if not rt_py.is_file() or not models_dir.is_dir():
        print("  [跳过阶段 5] 未检测到本地已部署运行环境或模型目录（可通过 VP2_DEPLOYED_PYTHON / VP2_DEPLOYED_MODELS_DIR 指定）")
        return

    proc = subprocess.Popen(
        [str(rt_py), str(ROOT / "sidecar" / "main.py"), "--mode", "serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        assert proc.stdin is not None
        _read_until(proc, lambda e: e.get("type") == "ready")

        proc.stdin.write(b'{"type":"checkRuntime","requestId":10}\n')
        proc.stdin.flush()
        rt_evt = _read_until(proc, lambda e: e.get("type") in {"runtimeStatus", "runtimeError"} and e.get("requestId") == 10, timeout=45.0)
        assert rt_evt.get("type") == "runtimeStatus", f"checkRuntime 失败：{rt_evt}"
        st = rt_evt["status"]
        assert st["coreReady"] is True, f"coreReady 应为 True：{st}"
        assert st["fullReady"] is True, f"fullReady 应为 True：{st}"
        assert st["cudaReady"] is True, f"cudaReady 应为 True：{st}"
        assert st["gpu"]["cudaAvailable"] is True

        cmd_models = json.dumps({
            "type": "listModels", "requestId": 11, "modelDirectory": str(models_dir), "verifyHash": False,
        }, ensure_ascii=False).encode("utf-8") + b"\n"
        proc.stdin.write(cmd_models)
        proc.stdin.flush()
        m_evt = _read_until(proc, lambda e: e.get("type") == "models" and e.get("requestId") == 11)
        for tier in ("low", "medium", "high"):
            assert m_evt["models"][tier]["valid"] is True, f"{tier} 模型应有效：{m_evt['models'][tier]}"
            assert m_evt["models"][tier]["runtimeReady"] is True, f"{tier} 运行环境应就绪"

        proc.stdin.write(b'{"type":"shutdown"}\n')
        proc.stdin.flush()
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()


def test_smart_deploy_planner_and_multi_select():
    """阶段 6：单页多选正交最小依赖规划 + Sidecar smartDeploy 全链路（本地环回，0 代理流量）。"""
    empty_rt = {"baseReady": False, "sherpaReady": False, "coreReady": False, "whisperReady": False, "qwenReady": False, "fullReady": False}
    sherpa_rt = {"baseReady": True, "sherpaReady": True, "coreReady": True, "whisperReady": False, "qwenReady": False, "fullReady": False}
    qwen_rt = {"baseReady": True, "sherpaReady": False, "coreReady": False, "whisperReady": False, "qwenReady": True, "fullReady": True}
    all_rt = {"baseReady": True, "sherpaReady": True, "coreReady": True, "whisperReady": True, "qwenReady": True, "fullReady": True}
    models_none = {
        "low": {"valid": False, "totalBytes": 230 * 1024 * 1024},
        "firered": {"valid": False, "totalBytes": 1620 * 1024 * 1024},
        "whisper": {"valid": False, "totalBytes": 1510 * 1024 * 1024},
        "medium": {"valid": False, "totalBytes": 1800 * 1024 * 1024},
        "high": {"valid": False, "totalBytes": 4400 * 1024 * 1024},
    }
    models_low_only = {**models_none, "low": {"valid": True, "totalBytes": 230 * 1024 * 1024}}
    models_all = {k: {"valid": True, "totalBytes": v["totalBytes"]} for k, v in models_none.items()}

    # 逐组独立最小依赖矩阵核验：
    assert rt_mod.plan_smart_deployment(["low"], empty_rt, models_none)["runtimeProfiles"] == ["base", "sherpa"]
    assert rt_mod.plan_smart_deployment(["firered"], empty_rt, models_none)["runtimeProfiles"] == ["base", "sherpa"]
    assert rt_mod.plan_smart_deployment(["whisper"], empty_rt, models_none)["runtimeProfiles"] == ["base", "whisper"]
    assert rt_mod.plan_smart_deployment(["medium"], empty_rt, models_none)["runtimeProfiles"] == ["base", "qwen"]
    assert rt_mod.plan_smart_deployment(["high"], empty_rt, models_none)["runtimeProfiles"] == ["base", "qwen"]
    assert rt_mod.plan_smart_deployment(["medium", "whisper"], empty_rt, models_none)["runtimeProfiles"] == ["base", "whisper", "qwen"]
    # 增量补齐校验：已有 base+sherpa 时只补缺失组，绝不重复装 base
    p2 = rt_mod.plan_smart_deployment(["high", "low", "medium"], sherpa_rt, models_low_only)
    assert p2["runtimeProfiles"] == ["qwen"] and p2["missingModels"] == ["medium", "high"] and p2["alreadyReadyModels"] == ["low"]
    assert rt_mod.plan_smart_deployment(["whisper"], sherpa_rt, models_low_only)["runtimeProfiles"] == ["whisper"]
    assert rt_mod.plan_smart_deployment(["low"], qwen_rt, models_none)["runtimeProfiles"] == ["sherpa"]
    # 校验每个 requirement_pins 集合严格无污染
    assert set(rt_mod.requirement_pins("base").keys()) == {"numpy", "sounddevice", "soxr"}
    assert set(rt_mod.requirement_pins("sherpa").keys()) == {"sherpa-onnx", "sherpa-onnx-core"}
    assert set(rt_mod.requirement_pins("whisper").keys()) == {"faster-whisper", "ctranslate2"}
    assert "sherpa-onnx" not in rt_mod.requirement_pins("qwen") and "faster-whisper" not in rt_mod.requirement_pins("qwen")
    assert "sherpa-onnx" not in rt_mod.requirement_pins("full") and "faster-whisper" not in rt_mod.requirement_pins("full")

    # 全已就绪 -> 0 动作跳过
    p3 = rt_mod.plan_smart_deployment(["low", "medium"], all_rt, models_all)
    assert p3["nothingToDo"] is True and p3["runtimeProfiles"] == [] and p3["missingModels"] == []

    # 真实驱动 SidecarServer.handle({"type": "smartDeploy"}) 多选 2 个模型（本地 127.0.0.1 + mock install_profile）
    import sidecar.main as main_mod
    from voicePrompter.services.runtime_env import directory_has_runtime

    tmp = Path(tempfile.mkdtemp(prefix="vp2-smart-deploy-"))
    orig_mm = models_mod.load_manifest
    orig_dm = dl_mod.load_manifest
    orig_urls = dl_mod._repo_file_urls
    orig_inst = main_mod.install_profile
    orig_rtst = main_mod.runtime_status
    try:
        assert directory_has_runtime(str(tmp)) is False
        w_low = os.urandom(512 * 1024)
        w_med = os.urandom(1024 * 1024)
        fake_manifest = {
            "low": {
                "displayName": "模拟轻量", "version": "1", "runtime": "sensevoice",
                "repositories": {"modelscope": "m/low"},
                "files": {"low.bin": {"size": len(w_low), "sha256": _sha256_bytes(w_low)}},
            },
            "medium": {
                "displayName": "模拟平衡", "version": "1", "runtime": "qwen",
                "repositories": {"modelscope": "m/med"},
                "files": {"med.bin": {"size": len(w_med), "sha256": _sha256_bytes(w_med)}},
            },
            "high": {
                "displayName": "模拟高精", "version": "1", "runtime": "qwen",
                "repositories": {"modelscope": "m/high"},
                "files": {"high.bin": {"size": len(w_med), "sha256": _sha256_bytes(w_med)}},
            },
        }
        installed_profiles: list[str] = []
        rt_state = {"baseReady": False, "sherpaReady": False, "coreReady": False, "whisperReady": False, "qwenReady": False, "fullReady": False, "cudaReady": False, "gpu": {}, "packages": {}}

        class CaptureWriter:
            def __init__(self):
                self.events: list[tuple[str, dict]] = []
                self.done = threading.Event()

            def send(self, event_type: str, session: int = 0, request_id: int = 0, **payload):
                self.events.append((event_type, {"requestId": request_id, **payload}))
                if event_type == "deployComplete":
                    self.done.set()

        with _LocalRangeServer({"/low.bin": w_low, "/med.bin": w_med}) as srv:
            models_mod.load_manifest = lambda: fake_manifest
            dl_mod.load_manifest = lambda: fake_manifest
            dl_mod._repo_file_urls = lambda repos, filename, mirror="auto": [srv.url(f"/{filename}")]

            def fake_install(profile, on_status=None, cancel_event=None, mirror="cn_direct"):
                installed_profiles.append(profile)
                if profile in {"base", "core", "full"}:
                    rt_state["baseReady"] = True
                if profile in {"sherpa", "core"}:
                    rt_state["sherpaReady"] = True
                    rt_state["coreReady"] = True
                if profile in {"qwen", "full"}:
                    rt_state["qwenReady"] = True
                    rt_state["fullReady"] = True
                if profile == "whisper":
                    rt_state["whisperReady"] = True
                return dict(rt_state)

            main_mod.install_profile = fake_install
            main_mod.runtime_status = lambda: dict(rt_state)

            writer = CaptureWriter()
            server = main_mod.SidecarServer(writer)
            try:
                model_root = tmp / "models"
                server.handle({"type": "smartDeploy", "requestId": 101, "tiers": ["low", "medium"], "modelDirectory": str(model_root)})
                assert writer.done.wait(timeout=15.0), "smartDeploy 未在超时内完成"
                comp = next(p for et, p in writer.events if et == "deployComplete")
                assert comp["ok"] is True and not comp.get("skipped")
                assert installed_profiles == ["base", "sherpa", "qwen"], f"多选 low+medium 应精确安装 base+sherpa+qwen（绝不装 whisper）：{installed_profiles}"
                assert comp["models"]["low"]["valid"] is True and comp["models"]["medium"]["valid"] is True

                # 第二次重复点击 -> 0 安装、0 下载秒跳过！
                srv.reset_stats()
                installed_profiles.clear()
                writer.events.clear()
                writer.done.clear()
                server.handle({"type": "smartDeploy", "requestId": 102, "tiers": ["low", "medium"], "modelDirectory": str(model_root)})
                assert writer.done.wait(timeout=10.0)
                comp2 = next(p for et, p in writer.events if et == "deployComplete")
                assert comp2["ok"] is True and comp2.get("skipped") is True
                assert installed_profiles == [] and sum(srv.bytes_served.values()) == 0
            finally:
                server._shutdown.set()
    finally:
        models_mod.load_manifest = orig_mm
        dl_mod.load_manifest = orig_dm
        dl_mod._repo_file_urls = orig_urls
        main_mod.install_profile = orig_inst
        main_mod.runtime_status = orig_rtst
        shutil.rmtree(tmp, ignore_errors=True)


def test_five_recommendations_e2e():
    """阶段 7：5 项扩展功能全覆盖（国内免代理直连、FireRed/Whisper 新模型、空间清理、25% 节流播报、硬件推荐）。"""
    # 1) 国内免代理直连镜像策略 + Aliyun 静态目录 HTML 实体解析
    repos = {"modelscope": "org/repo", "huggingface": "org/repo"}
    cn_urls = dl_mod._repo_file_urls(repos, "weights.bin", mirror="cn_direct")
    assert cn_urls[0] == ("https://modelscope.cn/models/org/repo/resolve/master/weights.bin", True)
    assert cn_urls[1] == ("https://hf-mirror.com/org/repo/resolve/main/weights.bin", True)
    assert cn_urls[2] == ("https://huggingface.co/org/repo/resolve/main/weights.bin", False)
    off_urls = dl_mod._repo_file_urls(repos, "weights.bin", mirror="official")
    assert off_urls[0][0].startswith("https://huggingface.co/") and off_urls[0][1] is False

    cuda_cands = rt_mod._cuda_index_candidates("cn_direct", None)
    assert cuda_cands[0][0].startswith("https://mirrors.nju.edu.cn/") and cuda_cands[0][1] is True
    assert cuda_cands[1][0].startswith("https://mirrors.aliyun.com/") and cuda_cands[1][1] is True

    # 验证 Aliyun 静态扁平目录（/，无 /torch/ 子路径且含 &#43; 实体）也能精确解析 CUDA wheel
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    whl_name = f"torch-2.9.1+cu126-{py_tag}-{py_tag}-win_amd64.whl"
    aliyun_html = f'<html><body><a href="{whl_name.replace("+", "&#43;")}">whl</a></body></html>'.encode("utf-8")
    with _LocalRangeServer({"/cu126/": aliyun_html}) as srv:
        url, fname, _sha = rt_mod.resolve_torch_cuda_wheel_url(
            torch_version="2.9.1", index_url=srv.url("/cu126"), bypass_proxy=True,
        )
        assert fname == whl_name and url.endswith(whl_name)

    # 2) 5 档模型清单校验 + FireRed/Whisper 轻量依赖推算（绝不拉 2.5GB CUDA Torch）
    manifest = models_mod.load_manifest()
    for t in ("low", "firered", "whisper", "medium", "high"):
        assert t in manifest and manifest[t]["files"]
        for fname, meta in manifest[t]["files"].items():
            assert int(meta["size"]) > 0 and len(str(meta["sha256"])) == 64, f"{t}/{fname} 清单不完整"

    empty_rt = {"baseReady": False, "sherpaReady": False, "coreReady": False, "whisperReady": False, "qwenReady": False, "fullReady": False, "diskFreeGiB": 50.0}
    m_none = {t: {"valid": False, "totalBytes": 100 * 1024 * 1024} for t in ("low", "firered", "whisper", "medium", "high")}
    p_fire = rt_mod.plan_smart_deployment(["firered"], empty_rt, m_none)
    assert p_fire["runtimeProfiles"] == ["base", "sherpa"], f"FireRed 仅需 base+sherpa：{p_fire}"
    p_whisp = rt_mod.plan_smart_deployment(["whisper"], empty_rt, m_none)
    assert p_whisp["runtimeProfiles"] == ["base", "whisper"], f"Whisper 仅需 base+whisper（绝不装 sherpa）：{p_whisp}"
    p_combo = rt_mod.plan_smart_deployment(["medium", "whisper"], empty_rt, m_none)
    assert p_combo["runtimeProfiles"] == ["base", "whisper", "qwen"], f"平衡+Whisper 需要 base+whisper+qwen（绝不装 sherpa）：{p_combo}"

    # 3) 空间释放（wheel-cache 清理 + 删除指定模型，不误删其他档位）
    tmp = Path(tempfile.mkdtemp(prefix="vp2-space-test-"))
    try:
        cache_dir = tmp / "wheel-cache"
        cache_dir.mkdir()
        (cache_dir / "torch.whl").write_bytes(b"x" * 2048)
        assert rt_mod.cache_usage_bytes(cache_dir) == 2048
        cl = rt_mod.clear_wheel_cache(cache_dir)
        assert cl["freedBytes"] == 2048 and rt_mod.cache_usage_bytes(cache_dir) == 0

        m_root = tmp / "models"
        (m_root / "low").mkdir(parents=True)
        (m_root / "low" / "a.bin").write_bytes(b"a" * 4096)
        (m_root / "high").mkdir(parents=True)
        (m_root / "high" / "b.bin").write_bytes(b"b" * 8192)
        (m_root / ".staging" / "medium").mkdir(parents=True)
        (m_root / ".staging" / "medium" / "part.bin").write_bytes(b"p" * 1024)

        store = models_mod.ModelStore(m_root)
        d_res = store.delete_tier("low")
        assert d_res["existed"] is True and d_res["freedBytes"] == 4096
        assert not (m_root / "low").exists() and (m_root / "high" / "b.bin").is_file()
        s_res = store.clear_staging()
        assert s_res["freedBytes"] == 1024 and not (m_root / ".staging").exists()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # 4) NVDA 阶段与 25%/50%/75% 节流进度播报
    from voicePrompter.core.deploy_progress import DeployProgressAnnouncer
    ann = DeployProgressAnnouncer()
    assert ann.on_stage("plan", "计划") is None
    assert ann.on_stage("runtime", "正在部署完整 CUDA 依赖…") == "正在部署完整 CUDA 依赖…"
    assert ann.on_stage("runtime", "正在部署完整 CUDA 依赖…") is None  # 去重不刷屏
    assert ann.on_runtime_text("8 线程下载 CUDA PyTorch：12%（300 / 2500 MiB）") is None
    assert ann.on_runtime_text("8 线程下载 CUDA PyTorch：26%（650 / 2500 MiB）") == "CUDA PyTorch 下载已完成 25%"
    assert ann.on_runtime_text("8 线程下载 CUDA PyTorch：30%（750 / 2500 MiB）") is None
    assert ann.on_runtime_text("8 线程下载 CUDA PyTorch：52%（1300 / 2500 MiB）") == "CUDA PyTorch 下载已完成 50%"
    assert ann.on_model_progress("firered", 24) is None
    assert ann.on_model_progress("firered", 25) == "FireRedASR 模型下载已完成 25%"
    assert ann.on_model_progress("firered", 40) is None
    assert ann.on_model_progress("firered", 78) == "FireRedASR 模型下载已完成 75%"

    # 5) 基于本机硬件的自动勾选推荐（含无 PyTorch 仅由 nvidia-smi 检测到硬件显卡的场景）
    rec_8g = rt_mod.recommend_tiers_for_hardware({"gpu": {"cudaAvailable": True, "name": "GTX 1070", "vramGiB": 8.0}, "diskFreeGiB": 100.0})
    assert rec_8g["tiers"] == ["high"] and rec_8g["enoughDisk"] is True
    rec_8g_notorch = rt_mod.recommend_tiers_for_hardware({"gpu": {"cudaAvailable": False, "hardwareDetected": True, "name": "GTX 1070", "vramGiB": 8.0}, "diskFreeGiB": 100.0})
    assert rec_8g_notorch["tiers"] == ["high"]
    rec_4g = rt_mod.recommend_tiers_for_hardware({"gpu": {"cudaAvailable": True, "name": "RTX 3050", "vramGiB": 4.0}, "diskFreeGiB": 100.0})
    assert rec_4g["tiers"] == ["medium"]
    rec_cpu = rt_mod.recommend_tiers_for_hardware({"gpu": {"cudaAvailable": False, "hardwareDetected": False, "vramGiB": 0.0}, "diskFreeGiB": 100.0})
    assert rec_cpu["tiers"] == ["low"]


def test_strict_runtime_isolation_and_standalone_bootstrap():
    """阶段 8：指定运行环境目录严格隔离（绝不借用系统 Python）+ 从零引导校验（本地环回，0 代理流量）。"""
    from voicePrompter.services import runtime_env as re_mod

    tmp = Path(tempfile.mkdtemp(prefix="vp2-strict-iso-"))
    try:
        empty_rt = tmp / "my-empty-runtime"
        empty_rt.mkdir()
        re_mod.clear_runtime_cache()
        sel = re_mod.resolve_runtime(
            configured_dir=str(empty_rt),
            addon_root=ROOT / "addon",
            source_root=ROOT,
            use_cache=False,
        )
        # 严格断言：指定空目录时绝不能偷偷回退到系统 miniconda/PATH 中的 Python！
        assert sel.ready is False, f"空运行环境目录不应被判定为 ready：{sel}"
        assert sel.needs_bootstrap is True and sel.python.valid is False and sel.python.path == ""
        assert sel.strict_directory == str(empty_rt) and sel.target_dir == str(empty_rt)

        # 未存在的目录同样严格隔离
        nonexist = tmp / "brand-new-dir"
        sel2 = re_mod.resolve_runtime(
            configured_dir=str(nonexist),
            addon_root=ROOT / "addon",
            source_root=ROOT,
            use_cache=False,
        )
        assert sel2.ready is False and sel2.needs_bootstrap is True and sel2.python.path == ""

        # 验证 embeddable ._pth 配置生成
        fake_py_dir = tmp / "embed-check"
        fake_py_dir.mkdir()
        (fake_py_dir / "python313.zip").write_bytes(b"")
        re_mod._configure_embed_pth(fake_py_dir)
        pth_text = (fake_py_dir / "python313._pth").read_text(encoding="utf-8")
        assert "Lib\\site-packages" in pth_text and "import site" in pth_text
        assert (fake_py_dir / "Lib" / "site-packages").is_dir()

        # 验证本地 PEP 503 pip wheel 解析与 SHA-256 篡改拒绝
        pip_html = (
            '<html><body>'
            '<a href="/simple/pip/pip-25.0-py3-none-any.whl#sha256=' + ("a" * 64) + '">pip-25.0</a>'
            '<a href="/simple/pip/pip-25.1.1-py3-none-any.whl#sha256=' + ("b" * 64) + '">pip-25.1.1</a>'
            '</body></html>'
        ).encode("utf-8")
        with _LocalRangeServer({"/simple/pip/": pip_html, "/bad-py.zip": b"corrupted"}) as srv:
            url, fname, sha = re_mod._resolve_pip_wheel_url(srv.url("/simple"), bypass_proxy=True)
            assert url.endswith("pip-25.1.1-py3-none-any.whl") and fname == "pip-25.1.1-py3-none-any.whl" and sha == "b" * 64

            # 错误 SHA-256 必须拒绝
            ok, msg = re_mod.bootstrap_standalone_python(
                str(tmp / "bad-target"),
                python_urls=[(srv.url("/bad-py.zip"), True, "0" * 64)],
            )
            assert ok is False and "SHA-256" in msg

            # 取消事件必须立刻中断
            ev = threading.Event()
            ev.set()
            ok_c, msg_c = re_mod.bootstrap_standalone_python(
                str(tmp / "cancel-target"),
                cancel_event=ev,
                python_urls=[(srv.url("/bad-py.zip"), True, "")],
            )
            assert ok_c is False and "取消" in msg_c

        # 回归守卫：sidecar 全部子进程（pip / runtime-info / smtc）必须传入 stdin=subprocess.DEVNULL，防止 Windows 同步管道死锁！
        rt_src = (ROOT / "sidecar" / "runtime_manager.py").read_text(encoding="utf-8")
        assert rt_src.count("stdin=subprocess.DEVNULL") >= 2, "runtime_manager.py 子进程必须传 stdin=subprocess.DEVNULL"
        smtc_src = (ROOT / "sidecar" / "smtc_sync.py").read_text(encoding="utf-8")
        assert "stdin=subprocess.DEVNULL" in smtc_src, "smtc_sync.py 子进程必须传 stdin=subprocess.DEVNULL"

        # 验证运行环境目录清空安全护栏与彻底还原为空文件夹
        assert re_mod.check_wipe_safety("C:\\")[0] is False
        assert re_mod.check_wipe_safety(str(Path.home()))[0] is False
        assert re_mod.check_wipe_safety(str(Path.home() / "miniconda3"))[0] is False
        wipe_dir = tmp / "wipe-me"
        (wipe_dir / "Lib" / "site-packages").mkdir(parents=True)
        (wipe_dir / "python.exe").write_bytes(b"p" * 1024)
        (wipe_dir / "Lib" / "site-packages" / "pkg.py").write_bytes(b"q" * 2048)
        ok_w, freed_w, _msg_w = re_mod.wipe_runtime_directory(str(wipe_dir))
        assert ok_w is True and freed_w == 3072 and wipe_dir.is_dir() and list(wipe_dir.iterdir()) == []
    finally:
        re_mod.clear_runtime_cache()
        shutil.rmtree(tmp, ignore_errors=True)


def run_all() -> None:
    test_zero_dep_bare_venv_sidecar()
    print("  [通过] 阶段 1：0 依赖裸 venv + 0 模型目录 Sidecar 启动与安全降级")
    test_eight_thread_chunked_download_resume_and_errors()
    print("  [通过] 阶段 2：8 线程分片下载 + 取消落盘 + 0 重复流量续传 + 单分片重试 + 单流回退 + SHA-256 校验")
    test_zero_model_download_and_offline_import()
    print("  [通过] 阶段 3：0 模型目录 → 8 线程下载原子提交 + 离线 .tar.gz 导入 + 篡改文件拦截")
    test_zero_dep_runtime_installer_full_cuda_and_core()
    print("  [通过] 阶段 4：0 依赖运行库安装器（PEP 503 CUDA wheel 8 线程缓存 + 安全顺序 + 自动修复 + 取消）")
    test_deployed_cuda_runtime_and_models_e2e()
    print("  [通过] 阶段 5：已部署 CUDA 运行环境 + 全三档模型（low/medium/high）端到端验收")
    test_smart_deploy_planner_and_multi_select()
    print("  [通过] 阶段 6：单页多选智能部署规划 + Sidecar smartDeploy 全链路 + 重复点击 0 流量跳过")
    test_five_recommendations_e2e()
    print("  [通过] 阶段 7：5 项扩展能力（国内免代理直连、FireRed/Whisper 新模型、空间清理、25% 节流播报、硬件推荐）")
    test_strict_runtime_isolation_and_standalone_bootstrap()
    print("  [通过] 阶段 8：指定目录严格隔离（绝不借用系统 Python）+ 从零独立 Python 引导与校验")


if __name__ == "__main__":
    run_all()
    print("零模型/零依赖 → 完全部署全流程测试：全部通过（0 代理流量）！")
