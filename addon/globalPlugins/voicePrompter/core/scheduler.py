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
import re

from ..config import PROMPT_CONFIG
from .document import TimedDocument, Utterance, spoken_unit_count
from .rate import TempoTracker

_SUBCUE_SEP_RE = re.compile(r"[\s,，、;；]+")
# 常见中文自然分句边界（在这些字前面切分，或在“的/了/着/过”后切分，避免把“一样/现在”等词劈成两半）
_CN_CLAUSE_BEFORE = frozenset("但而却又也都就才是把被给让和与跟向往为因若当只再已还未曾亦将")
_CN_CLAUSE_AFTER = frozenset("的了着过吗呢吧啊呀")


def split_long_lyric_cue(text: str, line_duration: float) -> tuple[str, str, float] | None:
    """将单行过长且有足够演唱时长的 LRC 句自动拆为前后两段分拍提词，避免一次念太长导致提前读太多。

    返回 (part1, part2, part2_delay_seconds) 或 None（无需拆分）。
    """
    raw = (text or "").strip()
    total_units = spoken_unit_count(raw)
    if total_units < 10 or line_duration < 3.2:
        return None

    # 1. 优先按句内天然停顿符（空格/逗号/顿号/分号）就近中点拆分
    seps = list(_SUBCUE_SEP_RE.finditer(raw))
    if seps:
        best = None
        best_balance = 999
        for m in seps:
            left = raw[:m.start()].strip()
            right = raw[m.end():].strip()
            lu = spoken_unit_count(left)
            ru = spoken_unit_count(right)
            if lu >= 3 and ru >= 3:
                bal = abs(lu - ru)
                if bal < best_balance:
                    best_balance = bal
                    best = (left, right, lu)
        if best is not None:
            left, right, lu = best
            delay = min(line_duration * 0.68, max(1.8, lu * 0.42))
            if line_duration - delay >= 1.3:
                return left, right, round(delay, 2)

    # 2. 无标点长句（>=11 音节且本句演唱窗口 >= 4.2s）：优先找自然语法边界，绝不生硬把双字词劈成两半
    if total_units >= 11 and line_duration >= 4.2:
        ideal = len(raw) / 2.0
        best_idx: int | None = None
        best_score = 999.0
        lo = max(4, int(len(raw) * 0.35))
        hi = min(len(raw) - 4, int(len(raw) * 0.68))
        for pos in range(lo, hi + 1):
            ch = raw[pos]
            prev = raw[pos - 1]
            # 绝不切在连续 ASCII 英文单词内部
            if prev.isascii() and prev.isalpha() and ch.isascii() and ch.isalpha():
                continue
            dist = abs(pos - ideal)
            if ch in _CN_CLAUSE_BEFORE:
                score = dist - 1.8
            elif prev in _CN_CLAUSE_AFTER:
                score = dist - 1.2
            else:
                score = dist + 2.0
            if score < best_score:
                best_score = score
                best_idx = pos
        # 若找不到自然分句点且句子不算太长（<=12 字），宁可整句保留也不生劈词
        if best_idx is None or (best_score > 2.5 and total_units <= 12):
            return None
        left = raw[:best_idx].strip()
        right = raw[best_idx:].strip()
        lu = spoken_unit_count(left)
        ru = spoken_unit_count(right)
        if lu >= 4 and ru >= 4:
            delay = min(line_duration * 0.62, max(2.0, lu * 0.42))
            if line_duration - delay >= 1.5:
                return left, right, round(delay, 2)
    return None


def compute_lookahead_bounds(margin_seconds: float) -> tuple[float, float]:
    """根据单一提前提词余量自动推导安全的最小/最大提前量边界（秒），消除手动配置冲突。"""
    m = max(0.0, min(3.0, float(margin_seconds)))
    min_la = round(max(0.6, m + 0.5), 2)
    max_la = round(min(3.2, max(min_la + 0.8, m + 1.8)), 2)
    return min_la, max_la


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
        # 语速 50 约 6.2 字/秒，语速 73 约 7.9 字/秒，语速 30 约 4.8 字/秒
        rate = max(0, min(100, int(rate)))
        return max(2.6, min(12.5, 2.6 + (rate / 100.0) * 7.2))

    def estimate_seconds(self, text: str, voice_id: str, rate: int) -> float:
        units = spoken_unit_count(text)
        bucket = int(rate) // 5 * 5
        cps = self._cps_table.get((voice_id, bucket), self._default_cps(rate))
        # 加上 0.15s 语音引擎起播开销
        return 0.15 + (units / max(1.8, cps))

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
        self._pending_tail_cue: tuple[int, float, str, float] | None = None  # (idx, target_time, text, max_time)
        self._anchor_song_time: float | None = None
        self._anchor_monotonic: float | None = None
        self._media_playing: bool = False
        self.timeline_offset: float = 0.0   # LRC 与实际伴奏前奏的自动/手动偏移（正值表示 LRC 提前/伴奏更早开唱）
        self._offset_locked: bool = False

    def reset(self, *, keep_media_clock: bool = False) -> None:
        self.tempo.reset()
        self._cued_indices.clear()
        self._beeped_indices.clear()
        self._pending_tail_cue = None
        if not keep_media_clock:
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
        self._pending_tail_cue = None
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
        """由伴奏播放器（如内置播放器 / Windows SMTC）更新精确歌曲秒数。"""
        # 用不含 timeline_offset 的原始播放时钟检测大幅拖进度（>3 秒），避免非零偏移触发每帧误清 _cued_indices！
        if self._anchor_song_time is not None and self._anchor_monotonic is not None:
            raw_elapsed = max(0.0, float(now) - self._anchor_monotonic) if self._media_playing else 0.0
            raw_expected = max(0.0, self._anchor_song_time + raw_elapsed * self.tempo.ratio)
            if abs(float(song_time) - raw_expected) > 3.0:
                self._cued_indices.clear()
                self._beeped_indices.clear()
                self._pending_tail_cue = None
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

        # 1.5 长句下半段分拍提词（若当前句前半段已报出，在唱到下半段前再精准报出后半段，不提前 5 秒一口气念完）
        if document.mode == "singing_accompaniment" and self._pending_tail_cue is not None:
            t_idx, t_target, t_text, t_max = self._pending_tail_cue
            if song_time >= t_max:
                self._pending_tail_cue = None
            else:
                tail_est = self.estimator.estimate_seconds(t_text, voice_id, rate)
                tail_la = max(min_lookahead, min(max_lookahead, tail_est + margin_seconds))
                if (t_target - song_time) / max(0.5, self.tempo.ratio) <= tail_la:
                    self._pending_tail_cue = None
                    actions.append(
                        CueAction(
                            kind="prompt",
                            sentence_index=t_idx,
                            text=t_text,
                            short=False,
                            reason="sub_cue",
                        )
                    )

        # 2. 分别定位下一个待提前报词句（跳过已报句，避免密句阻塞）与下一个待踩拍提示音句（不因已报词跳过进唱提示音）
        prompt_target: Utterance | None = None
        beep_target: Utterance | None = None
        for item in document.utterances:
            if item.start_time is None:
                continue
            if item.start_time >= song_time - 0.15:
                if beep_target is None:
                    beep_target = item
                if prompt_target is None and item.index not in self._cued_indices:
                    prompt_target = item
                if beep_target is not None and prompt_target is not None:
                    break

        if prompt_target is not None and prompt_target.start_time is not None:
            time_until = prompt_target.start_time - song_time
            real_seconds_until = time_until / max(0.5, self.tempo.ratio)
            gap = document.gap_before(prompt_target.index)
            if gap is None:
                prev_start = document.utterances[prompt_target.index - 1].start_time if prompt_target.index > 0 else 0.0
                gap = max(0.0, prompt_target.start_time - (prev_start or 0.0))
            is_intro_or_interlude = (prompt_target.index == 0 and prompt_target.start_time >= 3.0) or (gap >= interlude_threshold)

            # 弹唱模式下，只有在前奏/长间奏期间由虚拟时钟主动提前报词；正常连唱仍由 ASR 精确跟唱触发
            if not (document.mode == "singing_live" and not is_intro_or_interlude):
                full_est = self.estimator.estimate_seconds(prompt_target.text, voice_id, rate)
                prompt_text, is_short = format_prompt_text(
                    prompt_target,
                    length_mode=length_mode,
                    available_seconds=gap if prompt_target.index > 0 else prompt_target.start_time,
                    estimated_full_seconds=full_est,
                )
                # 伴奏模式下若未触发短提示且本句过长（>=10字带停顿或>=11字且本句时长>=4.2s），自动拆为两段分拍提词！
                tail_plan: tuple[int, float, str, float] | None = None
                if document.mode == "singing_accompaniment" and not is_short and length_mode != "short":
                    nxt_utt = (
                        document.utterances[prompt_target.index + 1]
                        if prompt_target.index + 1 < len(document.utterances)
                        else None
                    )
                    line_dur = (
                        max(0.0, float(nxt_utt.start_time) - float(prompt_target.start_time))
                        if (nxt_utt is not None and nxt_utt.start_time is not None)
                        else 5.0
                    )
                    split_res = split_long_lyric_cue(prompt_text, line_dur)
                    if split_res is not None:
                        p1, p2, p2_delay = split_res
                        prompt_text = p1
                        tail_target = float(prompt_target.start_time) + p2_delay
                        tail_max = (
                            float(nxt_utt.start_time) - 0.6
                            if (nxt_utt is not None and nxt_utt.start_time is not None)
                            else tail_target + 3.0
                        )
                        tail_plan = (prompt_target.index, tail_target, p2, tail_max)

                speech_est = self.estimator.estimate_seconds(prompt_text, voice_id, rate)
                desired_lookahead = max(min_lookahead, min(max_lookahead, speech_est + margin_seconds))
                # 连唱相邻句（2.5s <= gap < 6.0s）：绝不在上一句刚开口前半段就抢报下一句，
                # 等唱过上一句中后段再准时报出下一句，避免“还很久没唱到就提前播”！
                if prompt_target.index > 0 and 2.5 <= gap < 6.0:
                    desired_lookahead = min(desired_lookahead, max(min_lookahead, gap * 0.48))

                if prompt_target.index not in self._cued_indices and real_seconds_until <= desired_lookahead:
                    self._cued_indices.add(prompt_target.index)
                    self._pending_tail_cue = tail_plan
                    actions.append(
                        CueAction(
                            kind="prompt",
                            sentence_index=prompt_target.index,
                            text=prompt_text,
                            short=is_short,
                            reason="interlude" if is_intro_or_interlude else "lookahead",
                        )
                    )

        # 3. 长间奏或长前奏开唱前 0.9 秒给一个轻提示音帮助进唱踩拍。
        if interlude_beep and beep_target is not None and beep_target.start_time is not None:
            b_gap = document.gap_before(beep_target.index)
            if b_gap is None:
                b_prev = document.utterances[beep_target.index - 1].start_time if beep_target.index > 0 else 0.0
                b_gap = max(0.0, beep_target.start_time - (b_prev or 0.0))
            b_intro_or_interlude = (beep_target.index == 0 and beep_target.start_time >= 3.0) or (b_gap >= interlude_threshold)
            b_real_until = (beep_target.start_time - song_time) / max(0.5, self.tempo.ratio)
            if (
                b_intro_or_interlude
                and beep_target.index not in self._beeped_indices
                and 0.15 <= b_real_until <= 1.0
            ):
                self._beeped_indices.add(beep_target.index)
                actions.append(CueAction(kind="beep", sentence_index=beep_target.index, reason="pre_entry_beep"))

        return actions
