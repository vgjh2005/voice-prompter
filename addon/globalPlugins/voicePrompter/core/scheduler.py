"""开唱前提前提词调度器（LookaheadScheduler）与通用语音耗时自校准器。

同时兼容两大唱歌场景：
1. 伴奏同步模式（singing_accompaniment）：
   由伴奏播放时间轴（SMTC 媒体进度或自由推进时钟）驱动，在每句开唱前
   `估算朗读耗时 + 反应余量` 秒准时念出歌词，前奏与长间奏均精准提前报词，
   并可在长间奏开唱前 1 秒触发轻提示音。
2. 弹唱/清唱模式（singing_live）：
   保留自由节奏的人声 ASR 超前匹配；当文稿为 LRC 时，在每次唱完一句校准虚拟时钟并
   结合实时节拍倍率（TempoTracker），在长间奏结束前提前念出下一段开唱歌词！
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import PROMPT_CONFIG
from .document import TimedDocument, Utterance, spoken_unit_count
from .rate import TempoTracker


@dataclass(frozen=True)
class CueAction:
    kind: str                  # "prompt" | "beep" | "sync_index"
    sentence_index: int
    text: str = ""
    short: bool = False
    reason: str = ""


class SpeechDurationEstimator:
    """对 100% NVDA 语音库通用的播报耗时估算与自校准器（无需导出 WAV）。"""

    def __init__(self):
        # key: (voice_id, rate_bucket) -> chars_per_second
        self._cps_table: dict[tuple[str, int], float] = {}

    @staticmethod
    def _default_cps(rate: int) -> float:
        # 语速 50 约 4.8 字/秒，语速 70 约 6.8 字/秒，语速 30 约 3.2 字/秒
        rate = max(0, min(100, int(rate)))
        return max(2.2, min(11.0, 2.2 + (rate / 100.0) * 6.0))

    def estimate_seconds(self, text: str, voice_id: str, rate: int) -> float:
        units = spoken_unit_count(text)
        bucket = int(rate) // 5 * 5
        cps = self._cps_table.get((voice_id, bucket), self._default_cps(rate))
        # 加上 0.25s 语音引擎起播开销
        return 0.25 + (units / max(1.8, cps))

    def observe(self, text: str, voice_id: str, rate: int, actual_seconds: float) -> None:
        units = spoken_unit_count(text)
        if units < 3 or actual_seconds < 0.25 or actual_seconds > 15.0:
            return
        measured_cps = max(1.8, min(12.0, units / max(0.15, actual_seconds - 0.15)))
        bucket = int(rate) // 5 * 5
        key = (voice_id, bucket)
        previous = self._cps_table.get(key, self._default_cps(rate))
        # 指数滑动平均，避免偶发卡顿污染估算
        self._cps_table[key] = round(previous * 0.65 + measured_cps * 0.35, 3)


def format_prompt_text(
    utterance: Utterance,
    length_mode: str = "auto",
    available_seconds: float | None = None,
    estimated_full_seconds: float = 1.6,
) -> tuple[str, bool]:
    """根据当前长度模式与可用空隙时间决定播报完整句还是短提示。"""
    text = utterance.text
    short_chars = PROMPT_CONFIG["shortPromptChars"]
    if length_mode == "short":
        return text[:short_chars], len(text) > short_chars
    if length_mode == "full":
        return text, False
    # auto 智能自适应：如果离下一句开唱时间紧迫（不够完整念完），自动缩短为短提示
    if available_seconds is not None and available_seconds < estimated_full_seconds + 0.45:
        if len(text) > short_chars:
            return text[:short_chars], True
    return text, False


class LookaheadScheduler:
    """LRC 时间轴提前量提词调度器（兼容伴奏同步与弹唱弹性节拍）。"""

    def __init__(self, duration_estimator: SpeechDurationEstimator | None = None):
        self.estimator = duration_estimator or SpeechDurationEstimator()
        self.tempo = TempoTracker()
        self._cued_indices: set[int] = set()
        self._beeped_indices: set[int] = set()
        self._anchor_song_time: float | None = None
        self._anchor_monotonic: float | None = None
        self._media_playing: bool = False
        self.timeline_offset: float = 0.0   # LRC 与实际伴奏前奏的自动/手动偏移（正值表示 LRC 提前/伴奏更早开唱）
        self._offset_locked: bool = False

    def reset(self) -> None:
        self.tempo.reset()
        self._cued_indices.clear()
        self._beeped_indices.clear()
        self._anchor_song_time = None
        self._anchor_monotonic = None
        self._media_playing = False
        self.timeline_offset = 0.0
        self._offset_locked = False

    def nudge_offset(self, delta_seconds: float) -> float:
        """手动微调时间轴偏移（如 ±0.5 秒），并清掉尚未唱到的已报词标记。"""
        self.timeline_offset = round(max(-30.0, min(30.0, self.timeline_offset + float(delta_seconds))), 2)
        self._offset_locked = True
        self._cued_indices.clear()
        self._beeped_indices.clear()
        return self.timeline_offset

    def lock_offset_from_asr(self, document: TimedDocument, matched_index: int, media_position: float) -> float | None:
        """伴奏同步模式下用首句人声自动校平前奏时差：返回新锁定的偏移秒数，未调整返回 None。"""
        if not document.is_timed or not (0 <= matched_index < len(document)):
            return None
        lrc_start = document.utterances[matched_index].start_time
        if lrc_start is None:
            return None
        # 当伴奏实际播到 media_position 时，歌手正在唱 lrc_start 这一句，
        # 因此 LRC 虚拟时间 = media_position + (lrc_start - media_position)
        delta = round(lrc_start - float(media_position), 2)
        if not (1.2 <= abs(delta - self.timeline_offset) <= 25.0):
            return None
        self.timeline_offset = delta
        self._offset_locked = True
        self._cued_indices = {i for i in range(0, matched_index + 1)}
        self._beeped_indices = {i for i in range(0, matched_index + 1)}
        return self.timeline_offset

    def mark_cued(self, index: int) -> None:
        self._cued_indices.add(index)

    def sync_media_timeline(self, song_time: float, playing: bool, now: float) -> None:
        """由伴奏播放器（如 Windows SMTC）更新精确歌曲秒数。"""
        # 如果检测到用户大幅拖拽进度条（跳跃超过 3 秒），重置已报词集合以便重新提前播报。
        current = self.current_song_time(now)
        if current is not None and abs(song_time - current) > 3.0:
            self._cued_indices.clear()
            self._beeped_indices.clear()
        self._anchor_song_time = max(0.0, float(song_time))
        self._anchor_monotonic = float(now)
        self._media_playing = bool(playing)

    def calibrate_from_asr(self, document: TimedDocument, matched_index: int, now: float) -> None:
        """弹唱/清唱（或无 SMTC 时）根据人声唱到的句子校准虚拟歌曲时间轴与唱速倍率。"""
        if not document.is_timed or not (0 <= matched_index < len(document)):
            return
        start = document.utterances[matched_index].start_time
        if start is None:
            return
        self.tempo.observe(matched_index, start, now)
        self._anchor_song_time = start
        self._anchor_monotonic = float(now)
        self._media_playing = True
        # 已唱到的句子及之前不再重复提前报词
        for idx in range(0, matched_index + 1):
            self._cued_indices.add(idx)

    def current_song_time(self, now: float) -> float | None:
        if self._anchor_song_time is None or self._anchor_monotonic is None:
            return None
        if not self._media_playing:
            return max(0.0, self._anchor_song_time + self.timeline_offset)
        elapsed = max(0.0, float(now) - self._anchor_monotonic)
        return max(0.0, self._anchor_song_time + elapsed * self.tempo.ratio + self.timeline_offset)

    def poll(
        self,
        document: TimedDocument,
        now: float,
        *,
        voice_id: str,
        rate: int,
        length_mode: str = "auto",
        margin_seconds: float = 1.0,
        min_lookahead: float = 1.8,
        max_lookahead: float = 5.0,
        interlude_beep: bool = True,
        interlude_threshold: float = 7.0,
    ) -> list[CueAction]:
        """按当前时间轴检查是否到达下一句的“开唱前提前报词点”或“长间奏踩点提示音点”。"""
        if not document.is_timed or not document.utterances:
            return []
        song_time = self.current_song_time(now)
        if song_time is None or not self._media_playing:
            return []

        actions: list[CueAction] = []
        # 1. 在伴奏模式下，自动把文稿当前句索引同步到当前正在唱的句（仅向前同步，不倒退打扰）。
        if document.mode == "singing_accompaniment":
            live_idx = document.index_at_time(song_time)
            if live_idx > document.index:
                actions.append(CueAction(kind="sync_index", sentence_index=live_idx, reason="media_clock"))

        # 2. 找到下一个尚未到达开唱时间、且尚未提前播报的句子。
        target: Utterance | None = None
        for item in document.utterances:
            if item.start_time is None:
                continue
            if item.start_time >= song_time - 0.15:
                target = item
                break
        if target is None or target.start_time is None:
            return actions

        time_until = target.start_time - song_time
        # 将歌曲时间差折算为真实墙钟秒数（弹唱慢唱时倍率 < 1，真实等待时间更长）
        real_seconds_until = time_until / max(0.5, self.tempo.ratio)

        gap = document.gap_before(target.index)
        if gap is None:
            prev_start = document.utterances[target.index - 1].start_time if target.index > 0 else 0.0
            gap = max(0.0, target.start_time - (prev_start or 0.0))
        is_intro_or_interlude = (target.index == 0 and target.start_time >= 3.0) or (gap >= interlude_threshold)

        # 弹唱模式下，只有在前奏/长间奏期间由虚拟时钟主动提前报词；正常连唱仍由 ASR 精确跟唱触发，
        # 避免自由变速弹唱时虚拟时钟过早抢跑！
        if document.mode == "singing_live" and not is_intro_or_interlude:
            return actions

        full_est = self.estimator.estimate_seconds(target.text, voice_id, rate)
        prompt_text, is_short = format_prompt_text(
            target,
            length_mode=length_mode,
            available_seconds=gap if target.index > 0 else target.start_time,
            estimated_full_seconds=full_est,
        )
        speech_est = self.estimator.estimate_seconds(prompt_text, voice_id, rate)
        desired_lookahead = max(min_lookahead, min(max_lookahead, speech_est + margin_seconds))

        if target.index not in self._cued_indices and real_seconds_until <= desired_lookahead:
            self._cued_indices.add(target.index)
            actions.append(
                CueAction(
                    kind="prompt",
                    sentence_index=target.index,
                    text=prompt_text,
                    short=is_short,
                    reason="interlude" if is_intro_or_interlude else "lookahead",
                )
            )

        # 3. 长间奏或长前奏开唱前 0.9 秒给一个轻提示音帮助进唱踩拍。
        if (
            interlude_beep
            and is_intro_or_interlude
            and target.index not in self._beeped_indices
            and 0.15 <= real_seconds_until <= 1.0
        ):
            self._beeped_indices.add(target.index)
            actions.append(CueAction(kind="beep", sentence_index=target.index, reason="pre_entry_beep"))

        return actions
