"""语音播报优先级仲裁器（SpeechArbiter）。

确保最关键的实时提词与阈值重读任务在任何情况下都能及时执行、绝不被低优先级状态播报打断或吞掉：
- PRIORITY_LYRIC_CUE (100)：伴奏实时报词 / 弹唱推进 / 手动翻句（最高优先级，立即抢占低优语音）
- PRIORITY_STALL_REMIND (80)：忘词卡壳达到阈值后的重读/续报（高优先级，抢占状态提示，绝不卡死）
- PRIORITY_COMMAND_ACK (50)：用户语音/快捷键指令确认（中优先级，不打断正在念的歌词，念完后立即补报）
- PRIORITY_STATUS (20)：后台加载/播放状态提示（最低优先级，高优播报进行中自动让路，绝不抢占提词）
"""
from __future__ import annotations

from dataclasses import dataclass

PRIORITY_LYRIC_CUE = 100
PRIORITY_STALL_REMIND = 80
PRIORITY_COMMAND_ACK = 50
PRIORITY_STATUS = 20


@dataclass(frozen=True)
class SpeechTask:
    token: int
    priority: int
    text: str
    lang: str
    kind: str  # "prompt" | "remind" | "command" | "status"
    created_at: float
    est_duration: float = 1.5
    ear_override: str | None = None
    max_wait_seconds: float = 0.0  # >0 时若排队超时则自动丢弃过期任务


class SpeechArbiter:
    """确定性单通道语音优先级调度与超时自愈状态机。"""

    def __init__(self) -> None:
        self._active: SpeechTask | None = None
        self._active_started: float = 0.0
        self._active_deadline: float = 0.0
        self._pending: SpeechTask | None = None
        self.last_finished_at: float = 0.0
        self.last_prompt_finished_at: float = 0.0

    @property
    def active(self) -> SpeechTask | None:
        return self._active

    @property
    def active_priority(self) -> int:
        return self._active.priority if self._active is not None else 0

    @property
    def is_busy(self) -> bool:
        return self._active is not None

    def _activate(self, task: SpeechTask, now: float) -> SpeechTask:
        self._active = task
        self._active_started = now
        # 按估算朗读时长设置紧凑看门狗（最短 2.2s，最长 8.0s），防止驱动漏回 finished 导致阈值重读永久卡死
        budget = max(2.2, min(8.0, float(task.est_duration) + 1.2))
        self._active_deadline = now + budget
        return task

    def submit(self, task: SpeechTask, now: float) -> tuple[SpeechTask | None, bool]:
        """提交一条播报任务，返回 (立即执行的任务或 None, 是否需要打断当前语音)。"""
        if not task.text:
            return None, False

        # 先检查当前活跃任务是否已超过看门狗时限（自动释放僵死锁）
        if self._active is not None and now >= self._active_deadline:
            self._finish_active_internal(now)

        cur = self._active
        if cur is None:
            return self._activate(task, now), False

        # 1. 更高优先级任务：立刻抢占！
        if task.priority > cur.priority:
            # 若被打断的是中优先级指令确认且仍新鲜，不再回头覆盖歌词；直接清掉更低优待播项
            if self._pending is not None and self._pending.priority < task.priority:
                self._pending = None
            return self._activate(task, now), True

        # 2. 同优先级任务：
        #    - 歌词提词 / 指令确认 / 状态：新任务覆盖旧任务（永远保持最新）
        #    - 阈值重读：当前已在重读时不自我打断
        if task.priority == cur.priority:
            if task.priority == PRIORITY_STALL_REMIND:
                return None, False
            return self._activate(task, now), True

        # 3. 更低优先级任务：绝不打断正在执行的高优任务！
        #    - P3 状态提示直接让路丢弃（不排队以免过时刷屏）
        #    - P1/P2（如卡壳重读或指令确认）暂存到最高优单槽待播，等当前高优播报结束立即补播
        if task.priority <= PRIORITY_STATUS:
            return None, False
        if self._pending is None or task.priority >= self._pending.priority:
            self._pending = task
        return None, False

    def _finish_active_internal(self, now: float) -> None:
        if self._active is not None:
            if self._active.kind in {"prompt", "remind"}:
                self.last_prompt_finished_at = now
            self.last_finished_at = now
            self._active = None
            self._active_started = 0.0
            self._active_deadline = 0.0

    def _pop_valid_pending(self, now: float) -> SpeechTask | None:
        cand = self._pending
        self._pending = None
        if cand is None:
            return None
        if cand.max_wait_seconds > 0.0 and (now - cand.created_at) > cand.max_wait_seconds:
            return None
        return cand

    def on_finished(self, token: int, now: float) -> SpeechTask | None:
        """当前语音播放结束时调用；若有未过期的待播任务则立刻提升执行。"""
        if self._active is None or self._active.token != token:
            return None
        self._finish_active_internal(now)
        nxt = self._pop_valid_pending(now)
        if nxt is not None:
            return self._activate(nxt, now)
        return None

    def poll_watchdog(self, now: float) -> tuple[bool, SpeechTask | None]:
        """定时看门狗：若底层语音驱动未回 finished，超时自动解锁并拉起待播任务。"""
        if self._active is None or now < self._active_deadline:
            return False, None
        self._finish_active_internal(now)
        nxt = self._pop_valid_pending(now)
        if nxt is not None:
            return True, self._activate(nxt, now)
        return True, None

    def cancel_all(self, now: float | None = None) -> None:
        if now is not None and self._active is not None:
            self._finish_active_internal(now)
        else:
            self._active = None
            self._active_started = 0.0
            self._active_deadline = 0.0
        self._pending = None
