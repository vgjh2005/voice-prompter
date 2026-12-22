"""本地 LRC/TXT 歌词曲库：毫秒级离线字面+拼音模糊检索与联网歌词自动缓存。"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..core.document import TimedDocument, is_lrc_content, load_text_file, normalize_text
from ..core.matcher import local_alignment
from ..core.phonetics import text_to_pinyin_key

_SAFE_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


@dataclass(frozen=True)
class SongCandidate:
    song_id: str
    title: str
    artist: str
    source: str                # "local" | "lrclib" | "netease" | "kugou"
    has_lrc: bool
    score: float
    preview: str = ""
    path: str = ""
    lyrics_text: str = ""

    @property
    def display_name(self) -> str:
        name = f"《{self.title}》" if self.title else "未命名歌曲"
        if self.artist:
            name += f" - {self.artist}"
        tag = "LRC 时间轴" if self.has_lrc else "纯歌词"
        src = "本地曲库" if self.source == "local" else self.source
        return f"{name}（{tag}，{src}）"


def sanitize_filename(name: str) -> str:
    cleaned = _SAFE_FILENAME.sub("_", (name or "").strip()).strip(". ")
    return cleaned[:96] or "untitled"


class LocalLyricsLibrary:
    """管理本地 LRC/TXT 歌词目录，支持按歌名、歌手或任意一句歌词离线搜歌。"""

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
    ) -> Path:
        """将联网搜到的 LRC/TXT 歌词自动缓存到本地曲库，以后离线秒开。"""
        root = self.ensure_dir()
        base = sanitize_filename(f"{artist} - {title}" if artist else title)
        ext = ".lrc" if is_lrc_content(lyrics_text) else ".txt"
        path = root / f"{base}{ext}"
        content = lyrics_text
        if ext == ".lrc" and "[ti:" not in content.lower():
            header = []
            if title:
                header.append(f"[ti:{title}]")
            if artist:
                header.append(f"[ar:{artist}]")
            header.append(f"[by:VoicePrompterV2-{source}]")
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
                )
            )
        return results

    def search(self, query: str, limit: int = 5, language: str = "zh") -> list[SongCandidate]:
        """用歌名、歌手或唱出来的任意 1～2 句歌词在本地曲库里离线模糊搜歌。"""
        norm_query = normalize_text(query)
        if not norm_query or not self.directory.is_dir():
            return []
        query_py = text_to_pinyin_key(norm_query, language=language)
        scored: list[SongCandidate] = []

        for item in self.list_songs():
            title_norm = normalize_text(f"{item.title} {item.artist}")
            best_score = 0.0
            best_preview = item.preview

            # 1. 歌名/歌手精确或子串命中
            if norm_query in title_norm or (title_norm and title_norm in norm_query):
                best_score = max(best_score, 0.96 if item.has_lrc else 0.90)
            else:
                title_py = text_to_pinyin_key(title_norm, language=language)
                if query_py and title_py and query_py in title_py:
                    best_score = max(best_score, 0.88)

            # 2. 逐句歌词字面 + 音素局部对齐（支持清唱任意一句副歌找歌！）
            try:
                doc = TimedDocument(item.lyrics_text, mode="singing_accompaniment", source_path=item.path)
            except Exception:
                continue
            # 拼接相邻两句窗口，覆盖跨行唱法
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
                    )
                )

        scored.sort(key=lambda item: (item.score, item.has_lrc), reverse=True)
        return scored[:limit]
