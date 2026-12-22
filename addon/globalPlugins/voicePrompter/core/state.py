"""单一真相源状态机（AppStateStore）与事件发布订阅。

所有 UI（NVDA 菜单、设置对话框、识别中心、搜歌窗口）都只读取和订阅此状态，
从架构层面彻底消除“菜单状态/启用状态与后台实际状态不同步”的问题。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

# 运行主状态：
# - stopped: 未启动跟随，麦克风已释放
# - loading: 已请求启动，正在加载识别模型或启动采集（此时麦克风尚未真正采集）
# - waiting: 已就绪采集但尚未载入文稿（等待语言指令或唱一句搜歌）
# - following: 正在跟随提词
# - paused: 已暂停自动推进，但麦克风仍可监听语言指令
# - song_search: 正在听唱片段以自动搜歌找词
VALID_RUN_STATES = ("stopped", "loading", "waiting", "following", "paused", "song_search")


@dataclass(frozen=True)
class AppState:
    run_state: str = "stopped"
    mode: str = "speech"                    # speech / singing_live / singing_accompaniment
    microphone_status: str = "released"     # idle / loading / capturing / mock / released / error
    recognizer_status: str = "已停止"
    actual_tier: str = "auto"
    language_status: str = "自动识别"
    clipboard_monitor: bool = False
    has_document: bool = False
    document_title: str = ""
    document_timed: bool = False
    sentence_index: int = 0                 # 0-based
    sentence_count: int = 0
    media_synced: bool = False
    media_title: str = ""
    media_position: float = 0.0
    pending_song_candidates: int = 0        # >0 表示正在等待用户确认搜歌候选

    @property
    def is_active(self) -> bool:
        return self.run_state in {"loading", "waiting", "following", "paused", "song_search"}

    @property
    def is_capturing(self) -> bool:
        return self.microphone_status in {"capturing", "mock"}

    @property
    def can_pause(self) -> bool:
        return self.run_state in {"following", "paused"}

    @property
    def can_capture_clipboard(self) -> bool:
        return self.run_state in {"stopped", "waiting"}

    @property
    def can_restore_session(self) -> bool:
        return self.run_state == "stopped"

    @property
    def can_open_recognition_center(self) -> bool:
        return self.run_state == "stopped"

    @property
    def can_search_song(self) -> bool:
        return self.run_state in {"stopped", "waiting", "paused", "song_search"}


class AppStateStore:
    """线程安全意识强的单源状态容器（变更时通知所有订阅者）。"""

    def __init__(self, initial: AppState | None = None):
        self._state = initial or AppState()
        self._listeners: list[Callable[[AppState, AppState], None]] = []

    @property
    def state(self) -> AppState:
        return self._state

    def subscribe(self, listener: Callable[[AppState, AppState], None]) -> Callable[[], None]:
        if listener not in self._listeners:
            self._listeners.append(listener)

        def unsubscribe():
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def update(self, **changes) -> AppState:
        if "run_state" in changes and changes["run_state"] not in VALID_RUN_STATES:
            raise ValueError(f"非法运行状态: {changes['run_state']}")
        previous = self._state
        current = replace(previous, **changes)
        if current == previous:
            return current
        self._state = current
        for listener in list(self._listeners):
            try:
                listener(previous, current)
            except Exception:
                # 单个视图订阅异常不能阻断其他订阅者与主状态流转。
                pass
        return current
