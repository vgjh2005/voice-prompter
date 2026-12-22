"""统一文稿与 LRC 时间轴解析引擎（支持 .txt 演讲稿/纯歌词与带时间戳 .lrc 歌词）。"""
from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from dataclasses import dataclass

MAX_TEXT_BYTES = 2 * 1024 * 1024
MAX_CHARS = 300_000
MAX_UTTERANCES = 10_000

_SENTENCE_SPLIT = re.compile(r"(?<=[。！？!?；;…])")
_CLAUSE_SPLIT = re.compile(r"(?<=[，,、：:])")
_NON_CONTENT = re.compile(r"[^\w\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]+")
_STAGE_TAG = re.compile(r"[\[\(（【][^\]\)）】]{1,20}[\]\)）】]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_KATAKANA_START = 0x30A1
_KATAKANA_END = 0x30F6
_KANA_OFFSET = 0x30A1 - 0x3041
_LRC_TIME = re.compile(r"\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]")
_LRC_META = re.compile(r"^\[(ti|ar|al|by|offset)\s*:(.*)\]$", re.IGNORECASE)
_CREDIT_LINE = re.compile(
    r"^\s*(?:作词|作曲|编曲|词|曲|原唱|演唱|歌手|制作人|混音|和声|吉他|贝斯|鼓手|钢琴|录音|监制|词曲|OP|SP)\s*[:：]",
    re.IGNORECASE,
)


class DocumentError(ValueError):
    """文稿读取或解析失败。"""


@dataclass(frozen=True)
class Utterance:
    index: int
    text: str
    normalized: str
    start_time: float | None = None   # 秒；纯 TXT 为 None，LRC 为非负浮点数
    end_time: float | None = None     # 秒；可由下一句 start_time 推算

    @property
    def has_time(self) -> bool:
        return self.start_time is not None


def fold_katakana(text: str) -> str:
    """将日文片假名折叠为平假名，便于日文歌词混写容错。"""
    if not text:
        return ""
    out = []
    for ch in text:
        code = ord(ch)
        if _KATAKANA_START <= code <= _KATAKANA_END:
            out.append(chr(code - _KANA_OFFSET))
        else:
            out.append(ch)
    return "".join(out)


def spoken_unit_count(text: str) -> float:
    """按实际发音节拍估算等效字数：汉字/假名/谚文各算 1 单元，英文单词按每 ~3.5 字母 1 单元，避免中英混唱高估朗读耗时。"""
    cleaned = _STAGE_TAG.sub("", text or "").strip()
    if not cleaned:
        return 1.0
    units = 0.0
    pos = 0
    for m in _LATIN_WORD_RE.finditer(cleaned):
        prefix = cleaned[pos:m.start()]
        units += sum(1.0 for c in prefix if not c.isspace() and _NON_CONTENT.match(c) is None)
        word_len = len(m.group(0))
        units += max(1.0, word_len / 3.5)
        pos = m.end()
    tail = cleaned[pos:]
    units += sum(1.0 for c in tail if not c.isspace() and _NON_CONTENT.match(c) is None)
    return max(1.0, round(units, 2))


def normalize_text(text: str, *, fold_kana: bool = False) -> str:
    """统一全半角、大小写、去舞台标记与标点，完整保留汉字、英文字母、数字、日文假名与韩文谚文。"""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _STAGE_TAG.sub("", cleaned)
    cleaned = _NON_CONTENT.sub("", cleaned)
    if fold_kana:
        cleaned = fold_katakana(cleaned)
    return cleaned.lower()


def is_lrc_content(text: str) -> bool:
    """判断文本是否为 LRC 时间轴歌词（至少包含 2 个时间戳标记）。"""
    return len(_LRC_TIME.findall(text or "")) >= 2


def parse_lrc(text: str) -> tuple[list[Utterance], dict[str, str]]:
    """解析 LRC 歌词，支持一行多时间戳展开、offset 偏移和元数据提取。"""
    metadata: dict[str, str] = {}
    offset_seconds = 0.0
    raw_entries: list[tuple[float, str]] = []

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        meta_match = _LRC_META.match(line)
        if meta_match:
            key = meta_match.group(1).lower()
            value = meta_match.group(2).strip()
            if key == "offset":
                try:
                    # LRC 规范：offset 单位毫秒，正值表示歌词整体提前，负值表示延后
                    offset_seconds = int(value) / 1000.0
                except ValueError:
                    pass
            elif value:
                metadata[key] = value
            continue

        times = list(_LRC_TIME.finditer(line))
        if not times:
            continue
        lyric = _LRC_TIME.sub("", line).strip()
        if not lyric:
            continue
        # 跳过纯演职员信息行（如 “作词：施人诚”）以免提词器念出无关信息，
        # 但如果整首歌几乎全是这类行则保留。
        if _CREDIT_LINE.match(lyric):
            continue
        normalized = normalize_text(lyric)
        if not normalized:
            continue
        for match in times:
            minutes = int(match.group(1))
            seconds = int(match.group(2))
            frac_str = match.group(3) or "0"
            if len(frac_str) == 1:
                frac = int(frac_str) / 10.0
            elif len(frac_str) == 2:
                frac = int(frac_str) / 100.0
            else:
                frac = int(frac_str[:3]) / 1000.0
            timestamp = max(0.0, minutes * 60.0 + seconds + frac - offset_seconds)
            raw_entries.append((timestamp, lyric))

    if not raw_entries:
        raise DocumentError("LRC 文件中未找到可演唱的歌词行")

    raw_entries.sort(key=lambda item: item[0])
    utterances: list[Utterance] = []
    for idx, (ts, lyric) in enumerate(raw_entries[:MAX_UTTERANCES]):
        next_ts = raw_entries[idx + 1][0] if idx + 1 < len(raw_entries) else None
        end_ts = next_ts if (next_ts is not None and next_ts > ts) else None
        utterances.append(
            Utterance(
                index=idx,
                text=lyric,
                normalized=normalize_text(lyric),
                start_time=round(ts, 3),
                end_time=round(end_ts, 3) if end_ts is not None else None,
            )
        )
    return utterances, metadata


def _split_long_speech_line(line: str, limit: int = 28) -> list[str]:
    if len(normalize_text(line)) <= limit:
        return [line]
    pieces: list[str] = []
    current = ""
    for part in _CLAUSE_SPLIT.split(line):
        part = part.strip()
        if not part:
            continue
        if current and len(normalize_text(current + part)) > limit:
            pieces.append(current)
            current = part
        else:
            current += part
    if current:
        pieces.append(current)
    result: list[str] = []
    for item in pieces:
        while len(item) > limit + 8:
            result.append(item[:limit])
            item = item[limit:]
        if item:
            result.append(item)
    return result


def segment_plain_text(text: str, mode: str = "speech") -> list[Utterance]:
    """按演讲或唱歌模式切分纯文本为句序列。"""
    singing = mode != "speech"
    lines: list[str] = []
    for raw_line in (text or "").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if singing:
            # 唱歌模式严格按行分句；超长单行仅按明显标点适度拆分
            if len(normalize_text(stripped)) > 36:
                lines.extend(_split_long_speech_line(stripped, limit=24))
            else:
                lines.append(stripped)
        else:
            for sentence in _SENTENCE_SPLIT.split(stripped):
                sentence = sentence.strip()
                if sentence:
                    lines.extend(_split_long_speech_line(sentence, limit=28))

    utterances: list[Utterance] = []
    for item in lines:
        norm = normalize_text(item)
        if not norm:
            continue
        utterances.append(Utterance(index=len(utterances), text=item, normalized=norm))
        if len(utterances) >= MAX_UTTERANCES:
            break
    if not utterances:
        raise DocumentError("文稿中没有可识别的有效文字")
    return utterances


def load_text_file(path: str) -> str:
    """安全读取 .txt 或 .lrc 文件（自动兼容 UTF-8 / UTF-8-BOM / GB18030）。"""
    if not path or not os.path.isfile(path):
        raise DocumentError("找不到指定的文稿或歌词文件")
    size = os.path.getsize(path)
    if size <= 0:
        raise DocumentError("文件内容为空")
    if size > MAX_TEXT_BYTES:
        raise DocumentError(f"文件过大（超过 {MAX_TEXT_BYTES // (1024 * 1024)} MB）")
    raw = open(path, "rb").read()
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "utf-16"):
        try:
            text = raw.decode(encoding)
            if len(text) > MAX_CHARS:
                raise DocumentError("文稿字符数超出上限")
            return text
        except UnicodeDecodeError:
            continue
    raise DocumentError("无法识别文件编码，请另存为 UTF-8 格式")


class TimedDocument:
    """统一文稿模型：同时承载纯文本演讲稿/歌词与带时间戳 LRC 歌词。"""

    def __init__(
        self,
        text: str,
        mode: str = "speech",
        source_path: str = "",
        from_clipboard: bool = False,
        title: str = "",
        artist: str = "",
    ):
        if not text or not text.strip():
            raise DocumentError("文稿内容为空")
        if len(text) > MAX_CHARS:
            raise DocumentError("文稿字符数超出上限")
        self.original_text = text
        self.mode = mode
        self.source_path = source_path
        self.from_clipboard = from_clipboard
        self.content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        self.metadata: dict[str, str] = {}
        self.is_timed = False
        self.utterances: list[Utterance] = []
        self.index = 0

        if is_lrc_content(text):
            self.utterances, self.metadata = parse_lrc(text)
            self.is_timed = True
        else:
            self.utterances = segment_plain_text(text, mode=mode)
            self.is_timed = False

        self.title = title or self.metadata.get("ti") or (
            os.path.splitext(os.path.basename(source_path))[0] if source_path else ""
        )
        self.artist = artist or self.metadata.get("ar", "")

    def __len__(self) -> int:
        return len(self.utterances)

    @property
    def current(self) -> Utterance:
        return self.utterances[self.index]

    @property
    def next(self) -> Utterance | None:
        return self.utterances[self.index + 1] if self.index + 1 < len(self.utterances) else None

    @property
    def display_title(self) -> str:
        if self.title and self.artist:
            return f"{self.title} - {self.artist}"
        return self.title or ("剪贴板文稿" if self.from_clipboard else "当前文稿")

    def set_position(self, index: int) -> int:
        self.index = max(0, min(len(self.utterances) - 1, int(index)))
        return self.index

    def advance(self) -> bool:
        if self.index + 1 < len(self.utterances):
            self.index += 1
            return True
        return False

    def previous(self) -> bool:
        if self.index > 0:
            self.index -= 1
            return True
        return False

    def change_mode(self, mode: str) -> None:
        """切换模式时尽量保留当前阅读/演唱的大致文本位置。"""
        if mode == self.mode:
            return
        anchor = self.current.normalized
        self.mode = mode
        if self.is_timed:
            # LRC 歌词保持时间轴行结构，不需要重新切句
            return
        new_utterances = segment_plain_text(self.original_text, mode=mode)
        self.utterances = new_utterances
        best_idx = 0
        if anchor:
            for item in new_utterances:
                if anchor[:4] and anchor[:4] in item.normalized:
                    best_idx = item.index
                    break
        self.index = best_idx

    def index_at_time(self, timestamp: float) -> int:
        """根据歌曲当前播放秒数查找对应句索引（仅带时间戳文稿有效）。"""
        if not self.is_timed or not self.utterances:
            return self.index
        chosen = 0
        for item in self.utterances:
            if item.start_time is not None and item.start_time <= timestamp:
                chosen = item.index
            else:
                break
        return chosen

    def interval_to_next(self, index: int | None = None) -> float | None:
        """返回指定句到下一句的 LRC 时间间隔（秒）；无时间戳或末句返回 None。"""
        idx = self.index if index is None else index
        if not self.is_timed or idx < 0 or idx + 1 >= len(self.utterances):
            return None
        cur_t = self.utterances[idx].start_time
        nxt_t = self.utterances[idx + 1].start_time
        if cur_t is None or nxt_t is None:
            return None
        return max(0.0, nxt_t - cur_t)
