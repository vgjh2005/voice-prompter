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

_STRONG_PUNCT_SPLIT = re.compile(r"(?<=[。！？；…])|(?<=[!?])|(?<=\.)(?=\s|$)")
_CLAUSE_PUNCT_SPLIT = re.compile(
    r"(?<=[，、：])|(?<=[,:])(?=\s|$|[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af])"
)
_WIDE_SPACE_SPLIT = re.compile(r"[ \t]{2,}|　+")
_NON_CONTENT = re.compile(r"[^\w\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]+")
_STAGE_TAG = re.compile(r"[\[\(（【][^\]\)）】]{1,20}[\]\)）】]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z0-9]+")
_KATAKANA_START = 0x30A1
_KATAKANA_END = 0x30F6
_KANA_OFFSET = 0x30A1 - 0x3041
_LRC_TIME = re.compile(r"\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]")
_INLINE_LRC_TIME = re.compile(r"<(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?>")
_SRT_RANGE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})\s*-->\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{1,2})[.,](\d{1,3})"
)
_LRC_META = re.compile(r"^\[(ti|ar|al|by|offset|length)\s*:(.*)\]$", re.IGNORECASE)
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
    start_time: float | None = None   # 秒；纯 TXT 为 None，LRC/SRT/VTT 为非负浮点数
    end_time: float | None = None     # 秒；增强 LRC / SRT / VTT 为真实句尾时间，普通 LRC 由下一句 start_time 推算
    has_exact_end: bool = False       # True 表示 end_time 来自真实字/句尾时间戳（非下一句 start_time 推算）
    word_timings: tuple[tuple[str, float, float], ...] = ()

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


def _parse_mmss_match(match: re.Match, offset_seconds: float = 0.0) -> float:
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    frac_str = match.group(3) or "0"
    if len(frac_str) == 1:
        frac = int(frac_str) / 10.0
    elif len(frac_str) == 2:
        frac = int(frac_str) / 100.0
    else:
        frac = int(frac_str[:3]) / 1000.0
    return max(0.0, minutes * 60.0 + seconds + frac - offset_seconds)


def _parse_enhanced_inline(raw_lyric: str, offset_seconds: float = 0.0) -> tuple[str, float | None, tuple[tuple[str, float, float], ...]]:
    """解析增强逐字 LRC 内的 `<mm:ss.xx>` 标签，返回 `(纯歌词文本, 真实句尾时间或 None, 逐词时间元组)`。"""
    matches = list(_INLINE_LRC_TIME.finditer(raw_lyric))
    if not matches:
        return raw_lyric.strip(), None, ()
    clean_text = _INLINE_LRC_TIME.sub("", raw_lyric).strip()
    parsed_points: list[tuple[int, int, float]] = [
        (m.start(), m.end(), _parse_mmss_match(m, offset_seconds)) for m in matches
    ]
    words: list[tuple[str, float, float]] = []
    exact_end: float | None = None
    for idx, (_s, e, ts) in enumerate(parsed_points):
        nxt_s = parsed_points[idx + 1][0] if idx + 1 < len(parsed_points) else len(raw_lyric)
        seg = raw_lyric[e:nxt_s].strip()
        if seg:
            end_t = parsed_points[idx + 1][2] if idx + 1 < len(parsed_points) else ts
            words.append((seg, round(ts, 3), round(max(ts, end_t), 3)))
        elif idx == len(parsed_points) - 1:
            exact_end = round(ts, 3)
    if exact_end is None and words:
        last_et = words[-1][2]
        if last_et > words[0][1]:
            exact_end = last_et
    return clean_text, exact_end, tuple(words)


def is_lrc_content(text: str) -> bool:
    """判断文本是否为 LRC 时间轴歌词（至少包含 2 个时间戳标记）。"""
    return len(_LRC_TIME.findall(text or "")) >= 2


def is_srt_or_vtt_content(text: str) -> bool:
    """判断文本是否为标准 SRT 或 WebVTT 字幕文件。"""
    hits = 0
    for line in (text or "").splitlines():
        if _SRT_RANGE.match(line):
            hits += 1
            if hits >= 1:
                return True
    return False


def _parse_hms_parts(h_str: str | None, m_str: str, s_str: str, ms_str: str) -> float:
    hours = int(h_str or 0)
    minutes = int(m_str)
    seconds = int(s_str)
    if len(ms_str) == 1:
        frac = int(ms_str) / 10.0
    elif len(ms_str) == 2:
        frac = int(ms_str) / 100.0
    else:
        frac = int(ms_str[:3]) / 1000.0
    return max(0.0, hours * 3600.0 + minutes * 60.0 + seconds + frac)


def parse_srt_or_vtt(text: str) -> tuple[list[Utterance], dict[str, str]]:
    """解析标准 SRT / WebVTT 字幕，保留每条字幕真实的 `start_time` 与 `end_time`（`has_exact_end=True`）。"""
    lines = (text or "").splitlines()
    raw_entries: list[tuple[float, float, str]] = []
    i = 0
    n = len(lines)
    while i < n:
        m = _SRT_RANGE.match(lines[i])
        if not m:
            i += 1
            continue
        st = _parse_hms_parts(m.group(1), m.group(2), m.group(3), m.group(4))
        et = max(st, _parse_hms_parts(m.group(5), m.group(6), m.group(7), m.group(8)))
        i += 1
        body_lines: list[str] = []
        while i < n and lines[i].strip():
            # 清理 VTT 内嵌样式标签（如 <c> / <i>）
            cleaned = re.sub(r"<[^>]+>", "", lines[i]).strip()
            if cleaned:
                body_lines.append(cleaned)
            i += 1
        body = " ".join(body_lines).strip()
        if body and normalize_text(body):
            raw_entries.append((st, et, body))

    if not raw_entries:
        raise DocumentError("SRT / WebVTT 字幕中未找到有效文本行")

    raw_entries.sort(key=lambda item: item[0])
    utterances: list[Utterance] = []
    for idx, (st, et, body) in enumerate(raw_entries[:MAX_UTTERANCES]):
        utterances.append(
            Utterance(
                index=idx,
                text=body,
                normalized=normalize_text(body),
                start_time=round(st, 3),
                end_time=round(et, 3),
                has_exact_end=True,
            )
        )
    return utterances, {}


_LEADING_STAGE_TAG = re.compile(r"^\s*(?:[\(\（\[【][^\]\)）】]{1,18}[\]\)）】]\s*)+")
_COLON_PREFIX_RE = re.compile(r"^\s*([^:：，,。！？!?]{1,22}?)\s*[:：]\s*(.*)$")
_ARTIST_DELIM_RE = re.compile(r"[/、,&，+]+|\b(?:feat\.?|ft\.?)\b", re.IGNORECASE)
_TITLE_DASH_RE = re.compile(r"\s+[-—–]\s+")
_PURE_DECOR_RE = re.compile(r"^[\s\-—–~～_=·•.。…*★☆♪♫♬]+$")


def _extract_artist_tokens(artist: str) -> set[str]:
    """拆分歌手字段为归一化集合（含括号内别名，用于纯结构识别头行与合唱歌手标记）。"""
    out: set[str] = set()
    if not artist:
        return out
    for part in _ARTIST_DELIM_RE.split(artist):
        p = part.strip()
        if not p:
            continue
        full = normalize_text(p)
        if full:
            out.add(full)
        # 提取括号内别名，如 "梁心颐 (Lara)" -> "梁心颐", "lara"
        for m in re.finditer(r"[\(\（\[【]([^\]\)）】]{1,20})[\]\)）】]", p):
            alias = normalize_text(m.group(1))
            if alias:
                out.add(alias)
        base = normalize_text(re.split(r"[\(\（\[【]", p, maxsplit=1)[0])
        if base:
            out.add(base)
    return out


def _is_composed_of_tokens(norm_text: str, tokens: set[str]) -> bool:
    """判断 norm_text 是否完全由 tokens 中的若干项拼接组成（顺序无关）。"""
    if not norm_text or not tokens:
        return False
    if norm_text in tokens:
        return True
    rem = norm_text
    matched = 0
    for tok in sorted(tokens, key=len, reverse=True):
        if not tok:
            continue
        while tok in rem:
            rem = rem.replace(tok, "", 1)
            matched += 1
    return matched > 0 and not rem


def _looks_like_artist_prefix(prefix_raw: str, artist_tokens: set[str]) -> bool:
    """判断冒号前标签是否属于目标歌手（全名、别名、组合或 >=2 字局部简称）。"""
    p_norm = normalize_text(prefix_raw)
    if not p_norm:
        return False
    if _is_composed_of_tokens(p_norm, artist_tokens):
        return True
    parts = [normalize_text(x) for x in _ARTIST_DELIM_RE.split(prefix_raw) if normalize_text(x)]
    if parts and all(
        any(part == at or (len(part) >= 2 and (part in at or at in part)) for at in artist_tokens)
        for part in parts
    ):
        return True
    return False


def _clean_lrc_entries(
    raw_entries: list[tuple[float, str, float | None, tuple[tuple[str, float, float], ...]]],
    metadata: dict[str, str],
    *,
    title: str = "",
    artist: str = "",
) -> list[tuple[float, str, float | None, tuple[tuple[str, float, float], ...]]]:
    """纯结构+统计 LRC 清洗引擎：彻底跳过歌名/歌手头行、演职员元信息与合唱歌手标记，只保留纯净歌词正文。"""
    if not raw_entries:
        return raw_entries

    eff_title = title or metadata.get("ti", "")
    eff_artist = artist or metadata.get("ar", "")
    title_norm = normalize_text(eff_title)
    title_base_norm = normalize_text(re.split(r"[\(\（\[【\-—–]", eff_title, maxsplit=1)[0]) if eff_title else ""
    artist_tokens = _extract_artist_tokens(eff_artist)
    meta_tokens = set(artist_tokens)
    if title_norm:
        meta_tokens.add(title_norm)
    if title_base_norm:
        meta_tokens.add(title_base_norm)

    # 1. 识别开头连续的元信息/演职员块（位于第一句真正歌词之前）
    #    以及统计全曲重复出现的“短标签 + 冒号”前缀（合唱歌手/分部标记的高频结构特征）
    prefix_counts: dict[str, int] = {}
    prefix_samples: list[tuple[str, str, str] | None] = []
    for _ts, lyric, _ee, _w in raw_entries:
        m = _COLON_PREFIX_RE.match(lyric)
        if m:
            left_raw = m.group(1).strip()
            right_raw = m.group(2).strip()
            left_norm = normalize_text(left_raw)
            if left_norm and len(left_norm) <= 10:
                prefix_counts[left_norm] = prefix_counts.get(left_norm, 0) + 1
                prefix_samples.append((left_raw, left_norm, right_raw))
                continue
        prefix_samples.append(None)

    # 判断开头的连续元信息/制作人员区块边界（最多扫描前 45 行，一旦遇到首句真正歌词即停止）
    opening_meta_end = 0
    n_total = len(raw_entries)
    for i in range(min(n_total, 45)):
        ts, lyric, _ee, _w = raw_entries[i]
        l_norm = normalize_text(lyric)
        if not l_norm or _PURE_DECOR_RE.match(lyric):
            opening_meta_end = i + 1
            continue
        # 整行被括号包裹的开头声明/标注（如 "(未经著作权人许可...)"）
        if _STAGE_TAG.fullmatch(lyric) or (
            (lyric.startswith("(") and lyric.endswith(")"))
            or (lyric.startswith("（") and lyric.endswith("）"))
            or (lyric.startswith("[") and lyric.endswith("]"))
            or (lyric.startswith("【") and lyric.endswith("】"))
        ):
            opening_meta_end = i + 1
            continue
        # 显式演职员行
        if _CREDIT_LINE.match(lyric):
            opening_meta_end = i + 1
            continue
        # 开头歌名 / 歌手 / "歌名 - 歌手" 头行
        is_title_artist_header = False
        if meta_tokens and _is_composed_of_tokens(l_norm, meta_tokens):
            is_title_artist_header = True
        elif _TITLE_DASH_RE.search(lyric) and ts <= 30.0:
            left_d, right_d = _TITLE_DASH_RE.split(lyric, maxsplit=1)
            ln, rn = normalize_text(left_d), normalize_text(right_d)
            if (
                (title_base_norm and (title_base_norm in ln or title_base_norm in rn))
                or (artist_tokens and (_is_composed_of_tokens(ln, artist_tokens) or _is_composed_of_tokens(rn, artist_tokens)))
                or (i == 0 and ts <= 10.0 and len(ln) <= 24 and len(rn) <= 24)
            ):
                is_title_artist_header = True
        if is_title_artist_header and ts <= 35.0:
            opening_meta_end = i + 1
            continue
        # 开头连续“短标签 : 值”元信息/制作人员块（纯结构+频次判定，零词表硬编码）：
        # - 制作人员/声明标签（词/曲/鼓/PGM/Program/录音室/本作品声明 等）在开头仅出现 1 次且非歌手名；
        # - 合唱分部标签（男:/女:/合:/周杰伦:）在全曲反复出现 (>=2 次) 或命中歌手名，遇到它们立刻结束开头区块！
        ps = prefix_samples[i]
        if ps is not None and ts <= 55.0:
            left_raw, left_norm, right_raw = ps
            right_norm = normalize_text(right_raw)
            is_singer_tag = (
                _looks_like_artist_prefix(left_raw, artist_tokens)
                or prefix_counts.get(left_norm, 0) >= 2
                or (len(left_norm) == 1 and len(right_norm) >= 7)
            )
            if not is_singer_tag and len(left_norm) <= 10:
                if right_raw and not re.search(r"[！？!?]", right_raw):
                    opening_meta_end = i + 1
                    continue
            elif not right_raw:
                opening_meta_end = i + 1
                continue
        # 一旦遇到第一句真正歌词，停止开头元信息区块扫描
        break

    # 检测结尾演职员/曲末挂尾声明块（最后最多 8 行，倒序扫描）
    track_len_sec = 0.0
    len_raw = (metadata.get("length") or "").strip()
    if ":" in len_raw:
        try:
            parts = len_raw.split(":")
            if len(parts) == 2:
                track_len_sec = int(parts[0]) * 60 + float(parts[1])
            elif len(parts) == 3:
                track_len_sec = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        except Exception:
            track_len_sec = 0.0

    closing_meta_start = n_total
    for i in range(n_total - 1, max(opening_meta_end - 1, n_total - 9), -1):
        _ts, lyric, _ee, _w = raw_entries[i]
        # 纯时间结构特征：挂在全曲末尾（距 [length] <= 1.5s）且与上一句相隔 >= 12s 的尾注行不可能是演唱歌词
        if (
            track_len_sec > 30.0
            and i > opening_meta_end
            and abs(_ts - track_len_sec) <= 1.5
            and (_ts - raw_entries[i - 1][0]) >= 12.0
        ):
            closing_meta_start = i
            continue
        if _PURE_DECOR_RE.match(lyric) or _CREDIT_LINE.match(lyric):
            closing_meta_start = i
            continue
        if (
            (lyric.startswith("(") and lyric.endswith(")"))
            or (lyric.startswith("（") and lyric.endswith("）"))
            or (lyric.startswith("【") and lyric.endswith("】"))
        ):
            closing_meta_start = i
            continue
        ps = prefix_samples[i]
        if ps is not None:
            left_raw, left_norm, right_raw = ps
            is_singer_tag = (
                _looks_like_artist_prefix(left_raw, artist_tokens)
                or prefix_counts.get(left_norm, 0) >= 2
            )
            if not is_singer_tag and len(left_norm) <= 10 and right_raw and not re.search(r"[！？!?]", right_raw):
                closing_meta_start = i
                continue
        break

    # 收集全曲确认的“分部/歌手前缀集合”（出现 >=2 次的短冒号前缀 或 命中歌手名 或 单字分部）
    singer_prefixes: set[str] = set()
    for i in range(opening_meta_end, closing_meta_start):
        ps = prefix_samples[i]
        if ps is None:
            continue
        left_raw, left_norm, _right_raw = ps
        if (
            len(left_norm) == 1
            or _looks_like_artist_prefix(left_raw, artist_tokens)
            or (len(left_norm) <= 6 and prefix_counts.get(left_norm, 0) >= 2)
        ):
            singer_prefixes.add(left_norm)

    cleaned: list[tuple[float, str, float | None, tuple[tuple[str, float, float], ...]]] = []
    for i in range(opening_meta_end, closing_meta_start):
        ts, lyric, exact_end, words = raw_entries[i]
        text = lyric.strip()
        if not text or _PURE_DECOR_RE.match(text):
            continue
        if _CREDIT_LINE.match(text):
            continue

        # 去掉行首括号舞台/分部标签，如 (男)、【合】、(周杰伦)、[合唱]
        text = _LEADING_STAGE_TAG.sub("", text).strip()
        if not text:
            continue

        # 去掉行首合唱歌手/分部冒号前缀，如 "男：..."、"女：..."、"合：..."、"周杰伦：..."、"梁心颐/周杰伦：..."
        m = _COLON_PREFIX_RE.match(text)
        if m:
            left_raw = m.group(1).strip()
            right_raw = m.group(2).strip()
            left_norm = normalize_text(left_raw)
            if left_norm in singer_prefixes or _looks_like_artist_prefix(left_raw, artist_tokens):
                text = _LEADING_STAGE_TAG.sub("", right_raw).strip()
                if not text:
                    continue

        # 跳过单独成行的歌手名、分部名或标题头（如合唱中间单独一行的 "周杰伦" / "梁心颐" / "合"）
        t_norm = normalize_text(text)
        if not t_norm:
            continue
        if _is_composed_of_tokens(t_norm, artist_tokens):
            continue
        if t_norm in singer_prefixes and len(t_norm) <= 6:
            continue
        if len(cleaned) == 0 and meta_tokens and _is_composed_of_tokens(t_norm, meta_tokens):
            continue

        cleaned.append((ts, text, exact_end, words))

    return cleaned or raw_entries


def parse_lrc(text: str, *, title: str = "", artist: str = "") -> tuple[list[Utterance], dict[str, str]]:
    """解析标准 LRC 与增强逐字 LRC，支持一行多时间戳展开、offset 偏移、精确句尾时间和自动歌词清洗。"""
    metadata: dict[str, str] = {}
    offset_seconds = 0.0
    raw_entries: list[tuple[float, str, float | None, tuple[tuple[str, float, float], ...]]] = []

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
        raw_lyric = _LRC_TIME.sub("", line).strip()
        if not raw_lyric:
            continue
        lyric, exact_end, words = _parse_enhanced_inline(raw_lyric, offset_seconds=offset_seconds)
        if not lyric:
            continue
        normalized = normalize_text(lyric)
        if not normalized:
            continue
        multi = len(times) > 1
        for match in times:
            timestamp = _parse_mmss_match(match, offset_seconds=offset_seconds)
            # 若一行含多时间戳（副歌复用），不强行套用单一 inline 绝对结束时间
            raw_entries.append((timestamp, lyric, None if multi else exact_end, () if multi else words))

    if not raw_entries:
        raise DocumentError("LRC 文件中未找到可演唱的歌词行")

    raw_entries.sort(key=lambda item: item[0])
    cleaned_entries = _clean_lrc_entries(raw_entries, metadata, title=title, artist=artist)

    utterances: list[Utterance] = []
    for idx, (ts, lyric, exact_end, words) in enumerate(cleaned_entries[:MAX_UTTERANCES]):
        next_ts = cleaned_entries[idx + 1][0] if idx + 1 < len(cleaned_entries) else None
        if exact_end is not None and exact_end > ts:
            end_ts = min(exact_end, next_ts) if (next_ts is not None and next_ts > ts) else exact_end
            has_exact = True
        else:
            end_ts = next_ts if (next_ts is not None and next_ts > ts) else None
            has_exact = False
        utterances.append(
            Utterance(
                index=idx,
                text=lyric,
                normalized=normalize_text(lyric),
                start_time=round(ts, 3),
                end_time=round(end_ts, 3) if end_ts is not None else None,
                has_exact_end=has_exact,
                word_timings=words,
            )
        )
    return utterances, metadata


def extract_remaining_text(text: str, matched_norm_end: int, overlap_chars: int = 2) -> str:
    """将归一化后的已读字符进度精确映射回原文，返回未读完的后半句（带少量重叠便于顺畅接词）。"""
    raw = (text or "").strip()
    if not raw or matched_norm_end <= 0:
        return raw
    # 构建原文字符下标与 normalize_text 下标的映射（同步跳过舞台标记与标点）
    cleaned_mask = [True] * len(raw)
    for m in _STAGE_TAG.finditer(raw):
        for i in range(m.start(), m.end()):
            cleaned_mask[i] = False

    norm_to_raw: list[int] = []
    for idx, ch in enumerate(raw):
        if not cleaned_mask[idx]:
            continue
        piece = _NON_CONTENT.sub("", unicodedata.normalize("NFKC", ch))
        if piece:
            for _ in piece:
                norm_to_raw.append(idx)

    total_norm = len(norm_to_raw)
    if total_norm <= 0:
        return raw
    if matched_norm_end >= total_norm:
        return ""
    ov = overlap_chars if matched_norm_end >= max(3, overlap_chars + 1) else 0
    start_norm = max(0, matched_norm_end - ov)
    raw_start = norm_to_raw[start_norm]
    remainder = raw[raw_start:].lstrip(" ，,、：:。！？!?；;…\t")
    return remainder or raw[raw_start:].strip()


def _hard_split_long_clause(clause: str, target_max: int = 16, hard_max: int = 24) -> list[str]:
    """对没有任何标点的超长连续片段按空格或字数安全切分，避免单句过长记不住。"""
    clause = clause.strip()
    if not clause:
        return []
    if spoken_unit_count(clause) <= hard_max:
        return [clause]
    # 优先尝试按多空格 / 全角空格拆分（中文纯歌词常见）
    wide_parts = [p.strip() for p in _WIDE_SPACE_SPLIT.split(clause) if p.strip()]
    if len(wide_parts) > 1:
        out: list[str] = []
        for p in wide_parts:
            out.extend(_hard_split_long_clause(p, target_max=target_max, hard_max=hard_max))
        return out
    # 其次按普通空格（英文长句/中英混排）拆分
    words = clause.split(" ")
    if len(words) > 1:
        pieces: list[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip() if cur else w
            if cur and spoken_unit_count(cand) > target_max:
                pieces.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            pieces.append(cur)
        if len(pieces) > 1:
            return pieces
    # 无空格纯汉字超长句：按 target_max 均匀切分，避免最后一段只剩 1-2 个字
    n = len(clause)
    chunks = max(2, (n + target_max - 1) // target_max)
    step = (n + chunks - 1) // chunks
    return [clause[i:i + step].strip() for i in range(0, n, step) if clause[i:i + step].strip()]


def segment_plain_text(
    text: str,
    mode: str = "speech",
    *,
    min_units: float = 5.0,
    max_units: float = 16.0,
    hard_max_units: float = 24.0,
) -> list[Utterance]:
    """按标点优先切分纯文本为句序列，并智能合并过短分句（避免 1~4 字碎句漏跟，又防超长句记不住）。

    规则：
    1. 强标点（。！？!?；;…）与分句标点（，,、：:）均作为候选切分点，不再机械按整行死切；
    2. 太短的分句（等效字数 < min_units，默认 5 字，如“大家好，”“其实，”）优先向后合并到同句下一分句
       （合并后不超过 max_units），若处于句尾则尝试向前合并（不超过 hard_max_units）；
    3. 无标点的超长行（> hard_max_units）再按空白或均匀字数安全拆分；
    4. 无法合并的独立短句（如独立一行“谢谢！”）保留原样，由匹配器短句快速推进策略及时提示。
    """
    _ = mode  # 演讲与纯文本唱歌统一遵循逐标点 + 短句智能合并策略
    lines: list[str] = []

    for raw_line in (text or "").splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue

        # 1. 先按强标点拆成若干完整语义句，再按逗号/顿号/冒号拆成分句，保留每段是否以强标点结尾
        raw_clauses: list[tuple[str, bool]] = []
        strong_parts = [s.strip() for s in _STRONG_PUNCT_SPLIT.split(stripped) if s.strip()]
        for s_part in strong_parts:
            sub_parts = [p.strip() for p in _CLAUSE_PUNCT_SPLIT.split(s_part) if p.strip()]
            for sub_idx, sub in enumerate(sub_parts):
                is_strong_end = (sub_idx == len(sub_parts) - 1)
                raw_clauses.append((sub, is_strong_end))

        # 2. 智能合并过短分句（< min_units）
        merged: list[tuple[str, bool]] = []
        i = 0
        total_raw = len(raw_clauses)
        while i < total_raw:
            cur_text, cur_strong = raw_clauses[i]
            cur_units = spoken_unit_count(cur_text) if normalize_text(cur_text) else 0.0

            # 向后吸收：当前分句太短且未到句末强标点 -> 与后一分句合并（只要不超 max_units）
            while cur_units < min_units and not cur_strong and i + 1 < total_raw:
                nxt_text, nxt_strong = raw_clauses[i + 1]
                combined = f"{cur_text}{nxt_text}"
                comb_units = spoken_unit_count(combined)
                if comb_units <= max_units or cur_units < 3.0 and comb_units <= hard_max_units:
                    cur_text = combined
                    cur_strong = nxt_strong
                    cur_units = comb_units
                    i += 1
                else:
                    break

            # 向前吸收：若仍是太短分句（如句尾“好不好？”或无法向后合并），尝试并入上一分句（同句未强结束优先）
            if cur_units < min_units and merged:
                prev_text, prev_strong = merged[-1]
                combined_back = f"{prev_text}{cur_text}"
                if not prev_strong and spoken_unit_count(combined_back) <= hard_max_units:
                    merged[-1] = (combined_back, cur_strong)
                    i += 1
                    continue

            merged.append((cur_text, cur_strong))
            i += 1

        # 3. 超长无标点分句安全拆分
        for item_text, _strong in merged:
            lines.extend(_hard_split_long_clause(item_text, target_max=int(max_units), hard_max=int(hard_max_units)))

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


def _parse_lrc_length(raw: str) -> float:
    """解析 LRC [length:mm:ss] 或纯秒数，失败返回 0.0。"""
    s = (raw or "").strip()
    if not s:
        return 0.0
    m = re.match(r"^(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?$", s)
    if m:
        mins = int(m.group(1))
        secs = int(m.group(2))
        frac_str = m.group(3) or "0"
        if len(frac_str) == 1:
            frac = int(frac_str) / 10.0
        elif len(frac_str) == 2:
            frac = int(frac_str) / 100.0
        else:
            frac = int(frac_str[:3]) / 1000.0
        return round(max(0.0, mins * 60.0 + secs + frac), 1)
    try:
        val = float(s)
        return round(val, 1) if val > 0 else 0.0
    except ValueError:
        return 0.0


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
        album: str = "",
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
            stem = os.path.splitext(os.path.basename(source_path))[0] if source_path else ""
            hint_artist, hint_title = artist, title
            if stem and not hint_title and not hint_artist and " - " in stem:
                left, right = stem.split(" - ", 1)
                if left.strip() and right.strip():
                    hint_artist, hint_title = left.strip(), right.strip()
            self.utterances, self.metadata = parse_lrc(text, title=hint_title, artist=hint_artist)
            self.is_timed = True
        elif is_srt_or_vtt_content(text):
            self.utterances, self.metadata = parse_srt_or_vtt(text)
            self.is_timed = True
        else:
            self.utterances = segment_plain_text(text, mode=mode)
            self.is_timed = False

        stem = os.path.splitext(os.path.basename(source_path))[0] if source_path else ""
        fallback_artist = ""
        fallback_title = stem
        if stem and not title and not self.metadata.get("ti") and not artist and not self.metadata.get("ar"):
            if " - " in stem:
                left, right = stem.split(" - ", 1)
                if left.strip() and right.strip():
                    fallback_artist = left.strip()
                    fallback_title = right.strip()

        self.title = title or self.metadata.get("ti") or fallback_title
        self.artist = artist or self.metadata.get("ar") or fallback_artist
        self.album = album or self.metadata.get("al", "")

    @property
    def estimated_duration(self) -> float:
        """返回歌曲时长（秒）：优先 [length:] 元数据，否则取时间轴末句时间。"""
        meta_len = _parse_lrc_length(self.metadata.get("length", ""))
        if meta_len > 0.0:
            return meta_len
        if self.is_timed and self.utterances:
            last = self.utterances[-1]
            t = last.end_time if (last.end_time is not None and last.end_time > 0) else last.start_time
            if t is not None and t > 0:
                return round(float(t), 1)
        return 0.0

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
        """返回指定句到下一句的开始时间间隔（秒）；无时间戳或末句返回 None。"""
        idx = self.index if index is None else index
        if not self.is_timed or idx < 0 or idx + 1 >= len(self.utterances):
            return None
        cur_t = self.utterances[idx].start_time
        nxt_t = self.utterances[idx + 1].start_time
        if cur_t is None or nxt_t is None:
            return None
        return max(0.0, nxt_t - cur_t)

    def gap_before(self, index: int | None = None) -> float | None:
        """返回进入指定句之前的真实停顿/间奏空隙（秒）。

        若前一句带有增强 LRC / SRT / VTT 的真实 `end_time`（`has_exact_end=True`），
        则精确计算 `cur.start_time - prev.end_time`（彻底区分“长拖音唱句”与“真正的间奏”）；
        否则回退为普通 LRC 的 `cur.start_time - prev.start_time`。
        """
        idx = self.index if index is None else index
        if not self.is_timed or idx < 0 or idx >= len(self.utterances):
            return None
        cur = self.utterances[idx]
        if cur.start_time is None:
            return None
        if idx == 0:
            return max(0.0, cur.start_time)
        prev = self.utterances[idx - 1]
        if prev.has_exact_end and prev.end_time is not None:
            return max(0.0, cur.start_time - prev.end_time)
        if prev.start_time is None:
            return None
        return max(0.0, cur.start_time - prev.start_time)
