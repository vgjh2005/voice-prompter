"""剪贴板监视与一键捕获（跟随期间自动忽略新文本，卸载时清理私有状态）。"""
from __future__ import annotations

import hashlib
from typing import Callable


class ClipboardMonitor:
    def __init__(
        self,
        timer,
        on_text: Callable[[str], None],
        on_ignored: Callable[[], None],
        on_toggle: Callable[[bool], None],
    ):
        self._timer = timer
        self._on_text = on_text
        self._on_ignored = on_ignored
        self._on_toggle = on_toggle
        self.enabled = False
        self._last_hash = ""

    def set_enabled(self, enabled: bool, interval_ms: int = 450) -> None:
        enabled = bool(enabled)
        if enabled == self.enabled:
            return
        self.enabled = enabled
        if self._timer is not None:
            try:
                if enabled:
                    self._timer.Start(interval_ms)
                else:
                    self._timer.Stop()
            except Exception:
                pass
        self._on_toggle(enabled)

    def clear_private_state(self) -> None:
        self._last_hash = ""
        self.enabled = False

    def read_now(self, getter: Callable[[], str]) -> bool:
        try:
            text = getter()
        except Exception:
            return False
        if not isinstance(text, str) or not text.strip():
            return False
        self._last_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self._on_text(text)
        return True

    def poll(self, getter: Callable[[], str], busy: bool) -> None:
        if not self.enabled:
            return
        try:
            text = getter()
        except Exception:
            return
        if not isinstance(text, str) or not text.strip():
            return
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if not self._last_hash:
            # 刚开启监视时仅记录当前基线，不把旧剪贴板自动冲进文稿。
            self._last_hash = digest
            return
        if digest == self._last_hash:
            return
        self._last_hash = digest
        if busy:
            self._on_ignored()
            return
        self._on_text(text)
