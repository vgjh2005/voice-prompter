"""剪贴板监视与一键捕获（Win32 序号零锁检测 + 完整基线防吞首次复制 + 跟随期间自动忽略）。"""
from __future__ import annotations

import ctypes
import hashlib
import os
from typing import Callable

_EMPTY_BASELINE = "__EMPTY__"


def _default_clipboard_seq() -> int | None:
    if os.name != "nt":
        return None
    try:
        return int(ctypes.windll.user32.GetClipboardSequenceNumber())
    except Exception:
        return None


class ClipboardMonitor:
    def __init__(
        self,
        timer,
        on_text: Callable[[str], None],
        on_ignored: Callable[[], None],
        on_toggle: Callable[[bool], None],
        seq_getter: Callable[[], int | None] | None = _default_clipboard_seq,
    ):
        self._timer = timer
        self._on_text = on_text
        self._on_ignored = on_ignored
        self._on_toggle = on_toggle
        self._seq_getter = seq_getter
        self.enabled = False
        self._last_hash = ""
        self._last_seq: int | None = None

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def _capture_baseline(self, getter: Callable[[], str] | None = None) -> None:
        self._last_seq = self._seq_getter() if self._seq_getter is not None else None
        if getter is not None:
            try:
                text = getter()
                if isinstance(text, str) and text.strip():
                    self._last_hash = self._hash_text(text)
                    return
            except Exception:
                pass
        # 无论开启时剪贴板为空还是为图片/文件，都立即确立基线，绝不吞掉用户随后第一次 Ctrl+C！
        self._last_hash = _EMPTY_BASELINE

    def set_enabled(
        self,
        enabled: bool,
        interval_ms: int = 450,
        getter: Callable[[], str] | None = None,
    ) -> None:
        enabled = bool(enabled)
        if enabled == self.enabled:
            return
        self.enabled = enabled
        if enabled:
            self._capture_baseline(getter=getter)
        else:
            self._last_hash = ""
            self._last_seq = None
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
        self._last_seq = None
        self.enabled = False

    def read_now(self, getter: Callable[[], str]) -> bool:
        try:
            text = getter()
        except Exception:
            return False
        if not isinstance(text, str) or not text.strip():
            return False
        self._last_seq = self._seq_getter() if self._seq_getter is not None else None
        self._last_hash = self._hash_text(text)
        self._on_text(text)
        return True

    def poll(self, getter: Callable[[], str], busy: bool) -> None:
        if not self.enabled:
            return
        seq = self._seq_getter() if self._seq_getter is not None else None
        if seq is not None:
            if self._last_seq is None:
                # 首次轮询补建基线
                self._capture_baseline(getter=getter)
                return
            if seq == self._last_seq:
                # 剪贴板完全未变化：直接返回，绝不调用 OpenClipboard 干扰其他软件复制！
                return

        try:
            text = getter()
        except Exception:
            # 另一程序刚按下 Ctrl+C 可能瞬时占用剪贴板，不推进 _last_seq 以便下个 tick 自动重试
            return

        if seq is not None:
            self._last_seq = seq

        if not isinstance(text, str) or not text.strip():
            self._last_hash = _EMPTY_BASELINE
            return

        digest = self._hash_text(text)
        if not self._last_hash:
            self._last_hash = digest
            return
        if digest == self._last_hash:
            return
        self._last_hash = digest
        if busy:
            self._on_ignored()
            return
        self._on_text(text)
