"""Sidecar 端 NDJSON 协议输出器（隔离原始 stdout，并以纯二进制 UTF-8 写出，彻底免疫 Windows GBK/代理字符崩溃）。"""
from __future__ import annotations

import json
import os
import sys
import threading

from .config import PROTOCOL_VERSION


class EventWriter:
    def __init__(self, hijack_stdout: bool = True):
        self._lock = threading.Lock()
        if hijack_stdout:
            proto_fd = os.dup(1)
            os.dup2(2, 1)
            sys.stdout = sys.stderr
            self._stream = os.fdopen(proto_fd, "wb", buffering=0)
        else:
            self._stream = getattr(sys.stdout, "buffer", sys.stdout)

    def send(self, event_type: str, session: int = 0, request_id: int = 0, **payload) -> None:
        message = {"protocol": PROTOCOL_VERSION, "type": event_type, "session": int(session)}
        if request_id:
            message["requestId"] = int(request_id)
        message.update(payload)
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n"
        raw = line.encode("utf-8", errors="replace")
        with self._lock:
            try:
                if isinstance(self._stream, object) and hasattr(self._stream, "write"):
                    if "b" in getattr(self._stream, "mode", "b"):
                        self._stream.write(raw)
                    else:
                        self._stream.write(raw.decode("utf-8", errors="replace"))
                    self._stream.flush()
            except OSError:
                pass
