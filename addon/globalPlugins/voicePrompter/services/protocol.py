"""统一 Sidecar NDJSON 协议收发与子进程生命周期管理。"""
from __future__ import annotations

import json
import threading
import time
from typing import Callable

from .jobs import attach as attach_job

PROTOCOL_VERSION = 2


def make_command(action: str, session: int = 0, request_id: int = 0, **payload) -> dict:
    message = {"protocol": PROTOCOL_VERSION, "type": action, "session": int(session)}
    if request_id:
        message["requestId"] = int(request_id)
    message.update(payload)
    return message


class SidecarProtocol:
    """管理单个常驻 Sidecar 子进程的 stdin/stdout NDJSON 双向通信。"""

    def __init__(
        self,
        popen_factory: Callable[[str, list[str]], object],
        on_event: Callable[[dict], None],
        on_exit: Callable[[int, bool], None],
        logger=None,
    ):
        self._popen_factory = popen_factory
        self._on_event = on_event
        self._on_exit = on_exit
        self._logger = logger
        self._process = None
        self._job = None
        self._closing = False
        self._write_lock = threading.Lock()
        self._reader_thread: threading.Thread | None = None

    @property
    def running(self) -> bool:
        proc = self._process
        return proc is not None and proc.poll() is None

    def start(self, executable: str, arguments: list[str]) -> None:
        self._closing = False
        proc = self._popen_factory(executable, arguments)
        self._process = proc
        self._job = attach_job(proc)
        self._reader_thread = threading.Thread(
            target=self._read_loop, args=(proc,), name="VoicePrompterSidecarReader", daemon=True,
        )
        self._reader_thread.start()

    def send(self, message: dict) -> bool:
        proc = self._process
        if proc is None or proc.poll() is not None or proc.stdin is None:
            return False
        raw = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._write_lock:
            try:
                proc.stdin.write(raw)
                proc.stdin.flush()
                return True
            except OSError:
                return False

    def stop(self, timeout: float = 3.0) -> None:
        self._closing = True
        proc, self._process = self._process, None
        job, self._job = self._job, None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    raw = (json.dumps(make_command("shutdown"), separators=(",", ":")) + "\n").encode("utf-8")
                    with self._write_lock:
                        try:
                            proc.stdin.write(raw)
                            proc.stdin.flush()
                        except OSError:
                            pass
            except Exception:
                pass
            try:
                if proc.stdin is not None:
                    proc.stdin.close()
            except Exception:
                pass
            deadline = time.monotonic() + max(0.3, float(timeout))
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.05)
            if proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
        if job is not None:
            job.close()

    def _read_loop(self, proc) -> None:
        try:
            stream = proc.stdout
            if stream is not None:
                for raw_line in iter(stream.readline, b""):
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        try:
                            self._on_event(event)
                        except Exception:
                            if self._logger:
                                self._logger.debug("处理 Sidecar 事件异常", exc_info=True)
        finally:
            try:
                code = proc.wait(timeout=1.0)
            except Exception:
                code = proc.poll() if proc.poll() is not None else -1
            closing = self._closing
            if self._process is proc:
                self._process = None
            try:
                self._on_exit(int(code), closing)
            except Exception:
                pass
