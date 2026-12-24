"""字面 + 音素（拼音/粤语近音）混合局部模糊匹配器。

特性：
1. 支持同音字/近音字高容错（大幅降低唱歌、方言口音或 ASR 误写导致的卡句）；
2. 支持句内多段增量自动累计与重叠去重（长句被识别器切碎也能流畅推进）；
3. 支持失位检测与连续投票后文恢复，防止副歌重复或环境噪音造成乱跳。
"""
from __future__ import annotations

from dataclasses import dataclass

from ..config import MATCH_CONFIG, PROMPT_CONFIG
from .document import TimedDocument, normalize_text
from .language_packs import get_registry
from .phonetics import canonicalize_for_language, char_match_score


@dataclass(frozen=True)
class Evidence:
    index: int
    similarity: float
    coverage: float
    position: float
    matched_chars: int
    matched_start: int = 0
    matched_end: int = 0


@dataclass(frozen=True)
class MatchDecision:
    evidence: Evidence | None
    advance_to: int | None = None
    prepare: bool = False
    lost: bool = False
    recovered: bool = False
    completed: bool = False


def local_alignment(
    expected: str,
    actual: str,
    language: str = "zh",
    phonetic: bool = True,
) -> tuple[float, int, int, int]:
    """带音素替换权重矩阵的 Smith-Waterman 局部对齐。"""
    n, m = len(expected), len(actual)
    if not n or not m:
        return 0.0, 0, 0, 0
    previous = [0.0] * (m + 1)
    start_i_prev = [0] * (m + 1)
    best_score = 0.0
    best_i = best_j = best_start_i = 0

    for i in range(1, n + 1):
        exp_ch = expected[i - 1]
        current = [0.0] * (m + 1)
        start_i_current = [i] * (m + 1)
        for j in range(1, m + 1):
            sub_delta = char_match_score(exp_ch, actual[j - 1], language=language, phonetic=phonetic)
            substitution = previous[j - 1] + sub_delta
            deletion = previous[j] - 1.0
            insertion = current[j - 1] - 1.0
            score = max(0.0, substitution, deletion, insertion)
            current[j] = score
            if score == 0.0:
                start_i_current[j] = i
            elif score == substitution:
                start_i_current[j] = start_i_prev[j - 1]
            elif score == deletion:
                start_i_current[j] = start_i_prev[j]
            else:
                start_i_current[j] = start_i_current[j - 1]
            if score > best_score:
                best_score = score
                best_i, best_j = i, j
                best_start_i = start_i_current[j]
        previous = current
        start_i_prev = start_i_current

    aligned = max(1, best_i - best_start_i)
    return min(1.0, best_score / (2.0 * aligned)), best_start_i, best_i, best_j


def compare(
    expected: str,
    actual: str,
    index: int,
    language: str = "zh",
    phonetic: bool = True,
) -> Evidence:
    similarity, start, end, _ = local_alignment(expected, actual, language=language, phonetic=phonetic)
    matched = max(0, end - start)
    return Evidence(
        index=index,
        similarity=similarity,
        coverage=matched / max(1, len(expected)),
        position=end / max(1, len(expected)),
        matched_chars=matched,
        matched_start=start,
        matched_end=end,
    )


class HybridMatcher:
    """支持字面+音素混合、多段增量累计与失位恢复的位置匹配器。"""

    def __init__(self):
        self._weak_results = 0
        self._recovery_index: int | None = None
        self._recovery_votes = 0
        self._tracked_index: int | None = None
        self._sentence_history = ""
        self.best_matched_end = 0
        self.lost = False

    def reset(self) -> None:
        self._weak_results = 0
        self._recovery_index = None
        self._recovery_votes = 0
        self._tracked_index = None
        self._sentence_history = ""
        self.best_matched_end = 0
        self.lost = False

    def _clear_recovery(self) -> None:
        self._recovery_index = None
        self._recovery_votes = 0

    @staticmethod
    def _merge_history(history: str, chunk: str) -> str:
        if not history:
            return chunk
        if not chunk:
            return history
        if history.endswith(chunk):
            return history
        max_overlap = min(len(history), len(chunk), 60)
        overlap = 0
        for size in range(max_overlap, 0, -1):
            if history[-size:] == chunk[:size]:
                overlap = size
                break
        return (history + chunk[overlap:])[-MATCH_CONFIG["maxRecognizedChars"]:]

    @staticmethod
    def _score_evidence(document: TimedDocument, item: Evidence) -> tuple[float, float, int]:
        return (
            item.similarity * min(1.0, item.coverage * 2.0),
            item.coverage,
            -abs(item.index - document.index),
        )

    def _best_normalized(
        self,
        document: TimedDocument,
        actual: str,
        language: str,
        phonetic: bool,
    ) -> Evidence | None:
        min_chars = 1 if len(document.current.normalized) <= 1 else MATCH_CONFIG["minChars"]
        if len(actual) < min_chars:
            return None
        singing = document.mode != "speech"
        ahead = MATCH_CONFIG["searchAheadSinging"] if singing else MATCH_CONFIG["searchAheadSpeech"]
        start = max(0, document.index - MATCH_CONFIG["searchBehind"])
        stop = min(len(document.utterances), document.index + ahead + 1)
        candidates = []
        for idx in range(start, stop):
            expected = document.utterances[idx].normalized
            if expected:
                exp_canon = canonicalize_for_language(expected, language) if phonetic else expected
                candidates.append(compare(exp_canon, actual, idx, language=language, phonetic=phonetic))
        if not candidates:
            return None
        return max(candidates, key=lambda item: self._score_evidence(document, item))

    def process(
        self,
        document: TimedDocument,
        text: str,
        language: str = "zh",
        final: bool = True,
        timing: str = "standard",
        preset: str = "standard",
        phonetic: bool = True,
    ) -> MatchDecision:
        if self._tracked_index != document.index:
            self._tracked_index = document.index
            self._sentence_history = ""
            self.best_matched_end = 0

        actual_raw = normalize_text(text)[-MATCH_CONFIG["maxRecognizedChars"]:]
        actual = canonicalize_for_language(actual_raw, language) if phonetic else actual_raw
        combined = self._merge_history(self._sentence_history, actual)
        direct_ev = self._best_normalized(document, actual, language, phonetic)
        combined_ev = (
            self._best_normalized(document, combined, language, phonetic)
            if combined != actual else None
        )
        if combined_ev is not None and (
            direct_ev is None
            or self._score_evidence(document, combined_ev) > self._score_evidence(document, direct_ev)
        ):
            evidence = combined_ev
        else:
            evidence = direct_ev

        pack = get_registry().get(language)
        if pack is not None and pack.thresholds:
            base = pack.thresholds
        else:
            base = MATCH_CONFIG["thresholds"]["yue" if language == "yue" else "zh"]
        offset = MATCH_CONFIG["presetOffsets"].get(preset, 0.0)
        # 弹唱/清唱模式下自动略微放宽容错，减少乐器伴奏干扰带来的漏跳。
        mode_offset = -0.03 if document.mode == "singing_live" else 0.0
        thresholds = {
            name: max(0.35, min(0.95, value + offset + mode_offset))
            for name, value in base.items()
        }

        reliable = False
        if evidence is not None and evidence.similarity >= thresholds["similarity"]:
            expected_len = len(document.utterances[evidence.index].normalized)
            min_reliable_chars = 1 if expected_len <= 1 else min(4, max(2, expected_len // 3))
            reliable = evidence.matched_chars >= min_reliable_chars and evidence.coverage >= 0.20

        if not reliable:
            self._clear_recovery()
            if final:
                short_current_piece = (
                    evidence is not None
                    and evidence.index == document.index
                    and evidence.similarity >= thresholds["similarity"]
                    and evidence.matched_chars >= 2
                )
                if short_current_piece:
                    self._sentence_history = combined
                self._weak_results += 1
                was_lost = self.lost
                self.lost = self._weak_results >= MATCH_CONFIG["lostAfterResults"]
                if self.lost:
                    self._sentence_history = ""
                return MatchDecision(evidence, lost=self.lost and not was_lost)
            return MatchDecision(evidence)

        was_lost = self.lost
        if final:
            self._weak_results = 0
            self.lost = False

        trigger_cfg = PROMPT_CONFIG["timing"].get(timing, PROMPT_CONFIG["timing"]["standard"])
        prepare = evidence.index == document.index and evidence.position >= trigger_cfg["prepare"]
        advance_to: int | None = None
        recovered = False
        completed = False

        if evidence.index == document.index:
            self._clear_recovery()
            expected_len = max(1, len(document.utterances[evidence.index].normalized))
            if evidence.matched_end > self.best_matched_end:
                self.best_matched_end = evidence.matched_end
            # 短句（<= 5 字）快速推进：一旦匹配过半即可立即提前报下一句，避免短句跟丢；
            # 长句（>= 16 字，标准/稍晚档）适当要求读到更接近句尾（剩余 <= 5 字或达到触发点），减少未读完就误跳。
            is_short_utt = expected_len <= 5
            if is_short_utt:
                min_cov = 0.40
                eff_trigger = min(trigger_cfg["trigger"], 0.50)
            else:
                min_cov = 0.42 if timing == "very_early" else 0.50
                eff_trigger = trigger_cfg["trigger"]
                if expected_len >= 16 and timing in {"standard", "late"}:
                    eff_trigger = max(eff_trigger, (expected_len - 5) / expected_len)
            enough_of_current = evidence.coverage >= min_cov and evidence.position >= eff_trigger
            # 在极早档或独立短句下允许 partial 在高置信度时也能提前报下一句，进一步压低延迟！
            can_trigger_now = (
                final
                or (timing == "very_early" and evidence.similarity >= thresholds["advance"] + 0.08)
                or (is_short_utt and evidence.similarity >= thresholds["advance"] + 0.05)
            )
            if can_trigger_now and enough_of_current and evidence.similarity >= thresholds["advance"]:
                if document.next is not None:
                    advance_to = document.index + 1
                else:
                    completed = True
        elif evidence.index > document.index:
            near_next = evidence.index == document.index + 1
            next_beginning = near_next and evidence.position <= MATCH_CONFIG["nextStartPosition"]
            strong_next = near_next and evidence.coverage >= 0.50 and evidence.position >= 0.55
            if final and evidence.similarity >= thresholds["recover"] and (next_beginning or strong_next):
                self._clear_recovery()
                advance_to = evidence.index
                recovered = was_lost
            elif final and evidence.similarity >= thresholds["recover"] and evidence.coverage >= 0.55:
                if self._recovery_index == evidence.index:
                    self._recovery_votes += 1
                else:
                    self._recovery_index = evidence.index
                    self._recovery_votes = 1
                if self._recovery_votes >= MATCH_CONFIG["recoverAfterResults"]:
                    advance_to = evidence.index
                    recovered = True
                    self._clear_recovery()
            elif final:
                self._clear_recovery()
        else:
            self._clear_recovery()

        if final:
            if advance_to is not None or completed:
                self._sentence_history = ""
            elif evidence.index == document.index:
                self._sentence_history = combined
        elif advance_to is not None or completed:
            self._sentence_history = ""

        return MatchDecision(
            evidence,
            advance_to=advance_to,
            prepare=prepare,
            lost=False,
            recovered=recovered,
            completed=completed,
        )
