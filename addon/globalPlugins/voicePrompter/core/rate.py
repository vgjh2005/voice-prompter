"""演讲语速跟随器与弹唱实时节拍伸缩器（TempoTracker）。"""
from __future__ import annotations


class SpeakingRateFollower:
    """根据演讲者实际字速平滑微调提词语速。"""

    def __init__(self, max_single_change: int = 8):
        self.max_single_change = max(1, int(max_single_change))
        self._sentence_index = -1
        self._sentence_start = 0.0
        self._last_time = 0.0
        self._smoothed_cps: float | None = None
        self._current_offset = 0

    def reset(self) -> None:
        self._sentence_index = -1
        self._sentence_start = 0.0
        self._last_time = 0.0
        self._smoothed_cps = None
        self._current_offset = 0

    def reset_sentence(self) -> None:
        self._sentence_index = -1
        self._sentence_start = 0.0

    def note_timing(self, now: float, paused: bool, protected: bool) -> None:
        if paused or protected:
            self._sentence_start = 0.0
        self._last_time = now

    def note(
        self,
        sentence_index: int,
        char_count: int,
        position: float,
        now: float,
        paused: bool,
        protected: bool,
    ) -> float | None:
        if paused or protected or char_count <= 0:
            self.note_timing(now, paused, protected)
            return self._smoothed_cps
        if sentence_index != self._sentence_index or self._sentence_start <= 0.0:
            self._sentence_index = sentence_index
            self._sentence_start = now
            self._last_time = now
            return self._smoothed_cps
        elapsed = now - self._sentence_start
        spoken_chars = char_count * max(0.0, min(1.0, position))
        if elapsed < 0.6 or spoken_chars < 4.0:
            return self._smoothed_cps
        cps = max(1.5, min(12.0, spoken_chars / elapsed))
        if self._smoothed_cps is None:
            self._smoothed_cps = cps
        else:
            self._smoothed_cps = self._smoothed_cps * 0.7 + cps * 0.3
        self._last_time = now
        return self._smoothed_cps

    def next_rate(self, base_rate: int, enabled: bool, mode: str) -> int:
        base_rate = max(0, min(100, int(base_rate)))
        if not enabled or mode != "speech" or self._smoothed_cps is None:
            return base_rate
        # 基准 4.5 字/秒对应 0 偏移，每快/慢 1 字/秒调整 4 点语速，单次变化受限。
        target_offset = int(round((self._smoothed_cps - 4.5) * 4.0))
        target_offset = max(-18, min(22, target_offset))
        delta = max(-self.max_single_change, min(self.max_single_change, target_offset - self._current_offset))
        self._current_offset += delta
        return max(0, min(100, base_rate + self._current_offset))


class TempoTracker:
    """弹唱/清唱实时节拍倍率估计器：对比 LRC 标准句间距与歌手实际演唱耗时。"""

    def __init__(self):
        self.ratio = 1.0  # >1 表示唱得比原曲快，<1 表示唱得比原曲慢
        self._last_index: int | None = None
        self._last_song_time: float | None = None
        self._last_wall_time: float | None = None

    def reset(self) -> None:
        self.ratio = 1.0
        self._last_index = None
        self._last_song_time = None
        self._last_wall_time = None

    def observe(self, index: int, song_time: float, wall_time: float) -> float:
        if (
            self._last_index is not None
            and self._last_song_time is not None
            and self._last_wall_time is not None
            and index > self._last_index
            and index - self._last_index <= 3
        ):
            expected_dt = song_time - self._last_song_time
            actual_dt = wall_time - self._last_wall_time
            if 1.0 <= expected_dt <= 25.0 and 0.8 <= actual_dt <= 35.0:
                sample = max(0.60, min(1.50, expected_dt / actual_dt))
                self.ratio = round(self.ratio * 0.65 + sample * 0.35, 3)
        self._last_index = index
        self._last_song_time = song_time
        self._last_wall_time = wall_time
        return self.ratio
