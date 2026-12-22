"""8 线程分片级断点续传下载器（4MiB 动态分片队列 + 状态落盘续传 + 单流回退 + SHA-256 强制校验）。

设计目标：
- 对支持 HTTP Range 的大文件（模型权重、2.5GB CUDA Torch wheel 等）使用 8 线程动态抢占 4MiB 分片；
- 每个分片完成后立即记录到 `<target>.part.state`，中途取消或断网重试时 **0 字节重复下载已完成分片**，省代理流量；
- 单个分片网络抖动自动重试 3 次，不丢弃整个大文件进度；
- 提交前强制校验文件大小与 SHA-256，校验通过才原子重命名为最终文件并清理状态文件。
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

USER_AGENT = "VoicePrompterV2/2.0"
DEFAULT_WORKERS = 8
DEFAULT_CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB 动态分片


class ParallelDownloadError(RuntimeError):
    """下载或完整性校验失败。"""


def _urlopen(req: urllib.request.Request, timeout: float, bypass_proxy: bool = False):
    if bypass_proxy:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        return opener.open(req, timeout=timeout)
    return urllib.request.urlopen(req, timeout=timeout)


def _probe_url(url: str, timeout: float, bypass_proxy: bool = False) -> tuple[int, bool]:
    """探测文件大小及服务器是否支持字节 Range（先 HEAD，不支持则发 bytes=0-0 探测）。"""
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    try:
        with _urlopen(req, timeout=timeout, bypass_proxy=bypass_proxy) as resp:
            length = int(resp.headers.get("Content-Length") or 0)
            accept_ranges = "bytes" in str(resp.headers.get("Accept-Ranges", "")).lower()
            if length > 0 and accept_ranges:
                return length, True
    except Exception:
        length, accept_ranges = 0, False

    # 部分镜像/代理在 HEAD 上不返回 Accept-Ranges，改用 1 字节 Range GET 精准确认。
    try:
        req_get = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})
        with _urlopen(req_get, timeout=timeout, bypass_proxy=bypass_proxy) as resp:
            status = getattr(resp, "status", 200)
            cr = str(resp.headers.get("Content-Range", ""))
            if status == 206 and "/" in cr:
                total_str = cr.rsplit("/", 1)[-1].strip()
                if total_str.isdigit():
                    return int(total_str), True
            cl = int(resp.headers.get("Content-Length") or 0)
            return cl or length, False
    except Exception:
        return length, accept_ranges


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_state(state_path: Path, total: int, chunk_size: int) -> set[int]:
    if not state_path.is_file():
        return set()
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if int(data.get("total", -1)) == total and int(data.get("chunkSize", -1)) == chunk_size:
            done = data.get("done")
            if isinstance(done, list):
                return {int(i) for i in done if isinstance(i, int) and i >= 0}
    except Exception:
        pass
    return set()


def _save_state(state_path: Path, url: str, total: int, chunk_size: int, done_chunks: set[int]) -> None:
    payload = {
        "url": url,
        "total": total,
        "chunkSize": chunk_size,
        "done": sorted(done_chunks),
    }
    tmp = state_path.with_suffix(state_path.suffix + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, state_path)
    except OSError:
        pass


def download_parallel(
    url: str,
    target: Path,
    *,
    expected_size: int = 0,
    expected_sha256: str = "",
    workers: int = DEFAULT_WORKERS,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    retries: int = 3,
    timeout: float = 25.0,
    bypass_proxy: bool = False,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    part_path = target.with_name(target.name + ".part")
    state_path = target.with_name(target.name + ".part.state")
    workers = max(1, min(16, int(workers)))
    chunk_size = max(256 * 1024, int(chunk_size))

    def check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("下载已取消")

    check_cancel()
    # 目标文件已完整存在且校验通过时直接复用，0 流量！
    if target.is_file():
        size_ok = (not expected_size) or (target.stat().st_size == expected_size)
        sha_ok = (not expected_sha256) or (_sha256_file(target).lower() == expected_sha256.lower())
        if size_ok and sha_ok:
            if on_progress:
                sz = target.stat().st_size
                on_progress(sz, sz)
            return target

    probed_total, supports_range = _probe_url(url, timeout, bypass_proxy=bypass_proxy)
    total = probed_total or int(expected_size or 0)

    if supports_range and total >= chunk_size and workers > 1:
        _download_chunked_resumable(
            url, part_path, state_path, total,
            workers=workers, chunk_size=chunk_size, retries=retries,
            timeout=timeout, bypass_proxy=bypass_proxy,
            cancel_event=cancel_event, on_progress=on_progress,
        )
    else:
        _download_single_with_retry(
            url, part_path, total, supports_range=supports_range, retries=retries,
            timeout=timeout, bypass_proxy=bypass_proxy,
            cancel_event=cancel_event, on_progress=on_progress,
        )

    check_cancel()
    actual_size = part_path.stat().st_size
    if expected_size and actual_size != expected_size:
        raise ParallelDownloadError(f"文件大小不匹配：期望 {expected_size}，实际 {actual_size}")
    if expected_sha256:
        actual_sha = _sha256_file(part_path)
        if actual_sha.lower() != expected_sha256.lower():
            # 校验不通过时清除损坏缓存，下次重下干净文件
            try:
                part_path.unlink(missing_ok=True)
                state_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise ParallelDownloadError(f"SHA-256 校验失败：{target.name}")

    os.replace(part_path, target)
    try:
        state_path.unlink(missing_ok=True)
    except OSError:
        pass
    return target


def _download_chunked_resumable(
    url: str,
    part_path: Path,
    state_path: Path,
    total: int,
    *,
    workers: int,
    chunk_size: int,
    retries: int,
    timeout: float,
    bypass_proxy: bool = False,
    cancel_event: threading.Event | None,
    on_progress: Callable[[int, int], None] | None,
) -> None:
    num_chunks = (total + chunk_size - 1) // chunk_size

    # 校验已有 .part 与 .part.state 是否匹配当前文件，匹配则秒级续传已完成分片！
    done_chunks: set[int] = set()
    if part_path.is_file() and part_path.stat().st_size == total:
        done_chunks = {idx for idx in _load_state(state_path, total, chunk_size) if idx < num_chunks}
    else:
        with part_path.open("wb") as handle:
            handle.truncate(total)
        try:
            state_path.unlink(missing_ok=True)
        except OSError:
            pass

    def chunk_bounds(idx: int) -> tuple[int, int]:
        start = idx * chunk_size
        end = min(total - 1, start + chunk_size - 1)
        return start, end

    def chunk_len(idx: int) -> int:
        s, e = chunk_bounds(idx)
        return e - s + 1

    already_bytes = sum(chunk_len(idx) for idx in done_chunks)
    if on_progress and already_bytes > 0:
        on_progress(already_bytes, total)

    pending: queue.Queue[int] = queue.Queue()
    for idx in range(num_chunks):
        if idx not in done_chunks:
            pending.put(idx)

    if pending.empty():
        return

    state_lock = threading.Lock()
    done_bytes = [already_bytes]
    last_state_flush = [time.monotonic()]
    first_error: list[BaseException | None] = [None]
    stop_workers = threading.Event()

    def is_cancelled() -> bool:
        return (cancel_event is not None and cancel_event.is_set()) or stop_workers.is_set()

    def worker_loop() -> None:
        while not is_cancelled():
            try:
                idx = pending.get_nowait()
            except queue.Empty:
                return
            start, end = chunk_bounds(idx)
            expected_len = end - start + 1
            chunk_ok = False
            last_exc: Exception | None = None

            for attempt in range(max(1, retries)):
                if is_cancelled():
                    return
                received_this_attempt = 0
                try:
                    req = urllib.request.Request(
                        url, headers={"User-Agent": USER_AGENT, "Range": f"bytes={start}-{end}"},
                    )
                    with _urlopen(req, timeout=timeout, bypass_proxy=bypass_proxy) as resp:
                        status = getattr(resp, "status", 206)
                        if status != 206:
                            raise ParallelDownloadError(f"服务器未返回 206 分片响应（HTTP {status}）")
                        buf = bytearray()
                        while True:
                            if is_cancelled():
                                return
                            piece = resp.read(256 * 1024)
                            if not piece:
                                break
                            buf.extend(piece)
                            received_this_attempt += len(piece)
                            with state_lock:
                                done_bytes[0] += len(piece)
                                if on_progress:
                                    on_progress(min(total, done_bytes[0]), total)
                        if len(buf) != expected_len:
                            raise ParallelDownloadError(f"分片 {idx} 长度不完整：{len(buf)}/{expected_len}")
                    with part_path.open("r+b") as out:
                        out.seek(start)
                        out.write(buf)
                    with state_lock:
                        done_chunks.add(idx)
                        now = time.monotonic()
                        if now - last_state_flush[0] >= 0.4:
                            _save_state(state_path, url, total, chunk_size, done_chunks)
                            last_state_flush[0] = now
                    chunk_ok = True
                    break
                except Exception as exc:
                    last_exc = exc
                    # 回退本次失败尝试计入的字节数，防止进度虚高
                    if received_this_attempt:
                        with state_lock:
                            done_bytes[0] = max(0, done_bytes[0] - received_this_attempt)
                    if attempt + 1 < retries and not is_cancelled():
                        time.sleep(min(2.0, 0.35 * (2 ** attempt)))

            if not chunk_ok and not is_cancelled():
                with state_lock:
                    if first_error[0] is None:
                        first_error[0] = last_exc or ParallelDownloadError(f"分片 {idx} 下载失败")
                stop_workers.set()
                return

    active_workers = min(workers, pending.qsize())
    try:
        with ThreadPoolExecutor(max_workers=active_workers) as pool:
            futs = [pool.submit(worker_loop) for _ in range(active_workers)]
            for fut in futs:
                fut.result()
    finally:
        # 无论完成、取消还是中途失败，落盘已完成分片表，下次零重复流量续传！
        with state_lock:
            if done_chunks:
                _save_state(state_path, url, total, chunk_size, done_chunks)

    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("下载已取消")
    if first_error[0] is not None:
        raise ParallelDownloadError(str(first_error[0]))


def _download_single_with_retry(
    url: str,
    part_path: Path,
    total: int,
    *,
    supports_range: bool,
    retries: int,
    timeout: float,
    bypass_proxy: bool = False,
    cancel_event: threading.Event | None,
    on_progress: Callable[[int, int], None] | None,
) -> None:
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("下载已取消")
        try:
            existing = part_path.stat().st_size if (supports_range and part_path.is_file()) else 0
            headers = {"User-Agent": USER_AGENT}
            mode = "wb"
            if existing > 0 and (not total or existing < total):
                headers["Range"] = f"bytes={existing}-"
                mode = "ab"
            else:
                existing = 0
            req = urllib.request.Request(url, headers=headers)
            with _urlopen(req, timeout=timeout, bypass_proxy=bypass_proxy) as resp:
                status = getattr(resp, "status", 200)
                if mode == "ab" and status != 206:
                    mode = "wb"
                    existing = 0
                if not total:
                    cl = int(resp.headers.get("Content-Length") or 0)
                    total = existing + cl if cl else 0
                downloaded = existing
                if on_progress and downloaded > 0:
                    on_progress(downloaded, total)
                with part_path.open(mode) as out:
                    while True:
                        if cancel_event is not None and cancel_event.is_set():
                            raise InterruptedError("下载已取消")
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if on_progress:
                            on_progress(downloaded, total)
            return
        except InterruptedError:
            raise
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(min(2.0, 0.4 * (2 ** attempt)))
    raise ParallelDownloadError(str(last_err or "单流下载失败"))
