"""本地 LRC/TXT 歌词曲库：毫秒级离线字面+拼音模糊检索与联网歌词自动缓存。"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..core.document import TimedDocument, is_lrc_content, load_text_file, normalize_text
from ..core.matcher import local_alignment
from ..core.phonetics import text_to_pinyin_key

_SAFE_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_TITLE_SUFFIX_SPLIT = re.compile(r"[\(\（\[【\-—–]")

SOURCE_LABELS: dict[str, str] = {
    "local": "本地曲库",
    "qqmusic": "QQ 音乐",
    "netease": "网易云音乐",
    "kugou": "酷狗音乐",
    "kuwo": "酷我音乐",
    "migu": "咪咕音乐",
}


def format_duration(seconds: float) -> str:
    """将秒数格式化为 mm:ss（超过 1 小时为 h:mm:ss），无效时长返回空串。"""
    try:
        total = int(round(float(seconds or 0.0)))
    except (TypeError, ValueError):
        return ""
    if total <= 0:
        return ""
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


@dataclass(frozen=True)
class SongCandidate:
    song_id: str
    title: str
    artist: str
    source: str                # "local" | "lrclib" | "netease" | "kugou" | "qqmusic"
    has_lrc: bool
    score: float
    preview: str = ""
    path: str = ""
    lyrics_text: str = ""
    duration: float = 0.0
    album: str = ""

    @property
    def source_label(self) -> str:
        return SOURCE_LABELS.get(self.source, self.source)

    @property
    def duration_text(self) -> str:
        return format_duration(self.duration) or "未知"

    @property
    def album_text(self) -> str:
        return self.album.strip() or "未知"

    @property
    def short_name(self) -> str:
        name = f"《{self.title}》" if self.title else "未命名歌曲"
        if self.artist:
            name += f" - {self.artist}"
        return name

    @property
    def display_name(self) -> str:
        tag = "LRC 时间轴" if self.has_lrc else "纯歌词"
        return (
            f"{self.short_name}，专辑：{self.album_text}，时长：{self.duration_text}"
            f"（{tag}，{self.source_label}）"
        )


def sanitize_filename(name: str) -> str:
    cleaned = _SAFE_FILENAME.sub("_", (name or "").strip()).strip(". ")
    return cleaned[:96] or "untitled"


class LocalLyricsLibrary:
    """管理本地 LRC/TXT 歌词目录，支持按歌名、歌手、专辑或任意一句歌词离线搜歌。"""

    def __init__(self, directory: str):
        self.directory = Path(directory)

    def set_directory(self, directory: str) -> None:
        self.directory = Path(directory)

    def ensure_dir(self) -> Path:
        self.directory.mkdir(parents=True, exist_ok=True)
        return self.directory

    def save_song(
        self,
        title: str,
        artist: str,
        lyrics_text: str,
        source: str = "online",
        album: str = "",
        duration: float = 0.0,
    ) -> Path:
        """将联网搜到的 LRC/TXT 歌词自动缓存到本地曲库，并保留专辑与时长元数据，以后离线秒开。"""
        root = self.ensure_dir()
        base = sanitize_filename(f"{artist} - {title}" if artist else title)
        ext = ".lrc" if is_lrc_content(lyrics_text) else ".txt"
        path = root / f"{base}{ext}"
        content = lyrics_text
        if ext == ".lrc":
            low = content.lower()
            header = []
            if title and "[ti:" not in low:
                header.append(f"[ti:{title}]")
            if artist and "[ar:" not in low:
                header.append(f"[ar:{artist}]")
            if album and "[al:" not in low:
                header.append(f"[al:{album}]")
            dur_str = format_duration(duration)
            if dur_str and "[length:" not in low:
                header.append(f"[length:{dur_str}]")
            if "[by:" not in low:
                header.append(f"[by:VoicePrompterV2-{source}]")
            if header:
                content = "\n".join(header) + "\n" + content
        tmp = path.with_suffix(ext + ".tmp")
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
        return path

    def list_songs(self) -> list[SongCandidate]:
        if not self.directory.is_dir():
            return []
        results: list[SongCandidate] = []
        for path in sorted(self.directory.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in {".lrc", ".txt"}:
                continue
            try:
                text = load_text_file(str(path))
                doc = TimedDocument(text, mode="singing_accompaniment", source_path=str(path))
            except Exception:
                continue
            preview = doc.utterances[0].text if doc.utterances else ""
            results.append(
                SongCandidate(
                    song_id=f"local:{path}",
                    title=doc.title or path.stem,
                    artist=doc.artist,
                    source="local",
                    has_lrc=doc.is_timed,
                    score=1.0,
                    preview=preview,
                    path=str(path),
                    lyrics_text=text,
                    duration=doc.estimated_duration,
                    album=doc.album,
                )
            )
        return results

    def search(self, query: str, limit: int = 24, language: str = "zh") -> list[SongCandidate]:
        """用歌名、歌手、专辑或唱出来的任意 1～2 句歌词在本地曲库里离线模糊搜歌。"""
        raw_query = (query or "").strip()
        norm_query = normalize_text(raw_query)
        if not norm_query or not self.directory.is_dir():
            return []
        raw_tokens = [normalize_text(tok) for tok in re.split(r"\s+", raw_query) if normalize_text(tok)]
        token_pinyins = [text_to_pinyin_key(tok, language=language) for tok in raw_tokens]
        query_py = text_to_pinyin_key(norm_query, language=language)
        scored: list[SongCandidate] = []

        for item in self.list_songs():
            t_norm = normalize_text(item.title)
            a_norm = normalize_text(item.artist)
            al_norm = normalize_text(item.album)
            stem_norm = normalize_text(Path(item.path).stem) if item.path else ""
            base_title = normalize_text(_TITLE_SUFFIX_SPLIT.split(item.title or "", maxsplit=1)[0])
            ta_norm = t_norm + a_norm
            at_norm = a_norm + t_norm
            meta_all = f"{t_norm} {a_norm} {al_norm} {stem_norm}"

            best_score = 0.0
            best_preview = item.preview

            # 1. 精确歌名 / 顺序无关的“歌名+歌手”或“歌手+歌名”
            if norm_query == t_norm or (a_norm and norm_query in {ta_norm, at_norm}):
                best_score = max(best_score, 1.0 if item.has_lrc else 0.96)
            elif base_title and norm_query == base_title:
                best_score = max(best_score, 0.95 if item.has_lrc else 0.91)

            # 2. 空格分词顺序无关匹配（支持“林俊杰 记得”“周杰伦 电影”“专辑名 歌名”等）
            if best_score < 0.96 and len(raw_tokens) >= 2:
                meta_py = (
                    text_to_pinyin_key(t_norm, language=language)
                    + " "
                    + text_to_pinyin_key(a_norm, language=language)
                    + " "
                    + text_to_pinyin_key(al_norm, language=language)
                )
                hit_cnt = 0
                for tok, tok_py in zip(raw_tokens, token_pinyins):
                    if tok in meta_all or (tok_py and len(tok) >= 2 and tok_py in meta_py):
                        hit_cnt += 1
                if hit_cnt == len(raw_tokens):
                    best_score = max(best_score, 0.94 if item.has_lrc else 0.90)
                elif hit_cnt > 0:
                    ratio = hit_cnt / len(raw_tokens)
                    best_score = max(best_score, round(0.50 + 0.28 * ratio, 3))

            # 3. 单字查询：精准命中歌名/歌手/专辑，避免单字在歌词全文里到处误命中
            if len(norm_query) == 1:
                if best_score < 0.95:
                    if t_norm.startswith(norm_query):
                        best_score = max(best_score, 0.88 if item.has_lrc else 0.84)
                    elif norm_query in t_norm:
                        best_score = max(best_score, 0.80 if item.has_lrc else 0.76)
                    elif norm_query in a_norm or norm_query in al_norm or norm_query in stem_norm:
                        best_score = max(best_score, 0.70 if item.has_lrc else 0.66)
            else:
                # 4. 字面子串与双顺序拼音匹配
                if best_score < 0.92:
                    if (
                        norm_query in t_norm
                        or norm_query in ta_norm
                        or norm_query in at_norm
                        or norm_query in stem_norm
                        or (t_norm and len(t_norm) >= 2 and t_norm in norm_query)
                    ):
                        best_score = max(best_score, 0.92 if item.has_lrc else 0.87)
                    elif al_norm and norm_query in al_norm:
                        best_score = max(best_score, 0.84 if item.has_lrc else 0.80)
                    elif query_py:
                        ta_py = text_to_pinyin_key(ta_norm, language=language)
                        at_py = text_to_pinyin_key(at_norm, language=language)
                        al_py = text_to_pinyin_key(al_norm, language=language) if al_norm else ""
                        if (ta_py and query_py in ta_py) or (at_py and query_py in at_py) or (al_py and query_py in al_py):
                            best_score = max(best_score, 0.86 if item.has_lrc else 0.82)

                # 5. 逐句歌词字面 + 音素局部对齐（支持清唱或输入任意一句副歌离线找歌）
                try:
                    doc = TimedDocument(item.lyrics_text, mode="singing_accompaniment", source_path=item.path)
                except Exception:
                    doc = None
                if doc is not None:
                    for idx, utt in enumerate(doc.utterances):
                        window = utt.normalized
                        if idx + 1 < len(doc.utterances):
                            window = (window + doc.utterances[idx + 1].normalized)[:64]
                        if not window:
                            continue
                        sim, start, end, _ = local_alignment(window, norm_query, language=language, phonetic=True)
                        matched = max(0, end - start)
                        query_cov = matched / max(1, len(norm_query))
                        line_score = sim * min(1.0, query_cov * 1.25)
                        if item.has_lrc:
                            line_score *= 1.04
                        if line_score > best_score:
                            best_score = min(1.0, line_score)
                            best_preview = utt.text

            if best_score >= 0.56:
                scored.append(
                    SongCandidate(
                        song_id=item.song_id,
                        title=item.title,
                        artist=item.artist,
                        source="local",
                        has_lrc=item.has_lrc,
                        score=round(best_score, 3),
                        preview=best_preview,
                        path=item.path,
                        lyrics_text=item.lyrics_text,
                        duration=item.duration,
                        album=item.album,
                    )
                )

        scored.sort(key=lambda item: (item.score, item.has_lrc), reverse=True)
        return scored[:limit]
