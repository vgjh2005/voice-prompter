"""会话持久化：记录上次打开的 TXT/LRC 文件路径、模式、句位置与内容哈希。"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path


class SessionStore:
    def __init__(self, path: str):
        self.path = Path(path)
        self._last_saved = 0.0

    def save(self, document, force: bool = False) -> None:
        if document is None or not getattr(document, "source_path", ""):
            return
        now = time.monotonic()
        if not force and now - self._last_saved < 1.2:
            return
        self._last_saved = now
        payload = {
            "version": 2,
            "path": document.source_path,
            "mode": document.mode,
            "position": int(document.index),
            "textSha256": document.content_hash,
            "title": getattr(document, "title", ""),
            "artist": getattr(document, "artist", ""),
            "savedAt": time.time(),
        }
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            pass

    def load(self) -> dict | None:
        if not self.path.is_file():
            return None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(data, dict) or not data.get("path"):
            return None
        if not os.path.isfile(data["path"]):
            return None
        return data
