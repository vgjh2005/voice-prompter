"""多源联网搜歌与带时间戳 LRC 歌词获取服务 + 真实歌词音素重排引擎。

核心提准机制：
1. 多窗口并发检索：对长唱段自动拆出整句 + 前/中/后子片段并发查询网易云、LRCLIB、酷狗，
   即使 ASR 有 20%~35% 同音错字，干净子片段仍能把真正的目标歌曲拉入候选池；
2. 真实歌词并发拉取 + 拼音/粤语近音 Smith-Waterman 重排：
   不再盲信搜索接口的字面排名，直接拿候选歌曲的真实 LRC 逐句做音素模糊比对，
   剔除无关误命中，并把真实命中句与完整 LRC 一并缓存返回（选中即 0ms 载入）。
"""
from __future__ import annotations

import base64
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

USER_AGENT = "VoicePrompterV2/2.0 (NVDA Accessible Prompter)"
HTTP_TIMEOUT = 6.0

_LRC_TAG = re.compile(r"\[[^\]]*\]")
_CREDIT_LINE = re.compile(
    r"^\s*(?:作词|作曲|编曲|词|曲|原唱|演唱|歌手|制作人|混音|和声|吉他|贝斯|鼓手|钢琴|录音|监制|词曲|OP|SP)\s*[:：]",
    re.IGNORECASE,
)
_NON_CONTENT = re.compile(r"[^\w\u4e00-\u9fff\u3400-\u4dbf]+")


def _load_phonetic_scorer():
    """加载插件内置的 20,992 字普通话+粤语近音比对函数（零额外依赖）。"""
    sidecar_dir = Path(__file__).resolve().parent
    for cand in (
        sidecar_dir.parent / "globalPlugins",
        sidecar_dir.parent / "addon" / "globalPlugins",
    ):
        if (cand / "voicePrompter" / "core" / "phonetics.py").is_file():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            try:
                from voicePrompter.core.matcher import local_alignment
                return local_alignment
            except Exception:
                pass
    return None


_PHONETIC_ALIGN = _load_phonetic_scorer()


def _normalize(text: str) -> str:
    return _NON_CONTENT.sub("", (text or "")).lower()


def _align_score(expected: str, actual: str, language: str = "zh") -> float:
    if not expected or not actual:
        return 0.0
    if _PHONETIC_ALIGN is not None:
        sim, start, end, _ = _PHONETIC_ALIGN(expected, actual, language=language, phonetic=True)
        matched = max(0, end - start)
        q_cov = matched / max(1, len(actual))
        return min(1.0, sim * (0.35 + 0.65 * min(1.0, q_cov * 1.15)))
    # 纯字面兜底
    common = sum(1 for ch in set(actual) if ch in expected)
    return common / max(1, len(set(actual)))


@dataclass
class OnlineSongResult:
    song_id: str
    title: str
    artist: str
    source: str
    has_lrc: bool
    score: float
    duration: float = 0.0
    preview: str = ""
    lyrics_text: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: float = HTTP_TIMEOUT):
    req_headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    request = urllib.request.Request(url, headers=req_headers)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _extract_lyric_lines(lrc_or_text: str) -> list[str]:
    lines = []
    for raw in (lrc_or_text or "").splitlines():
        text = _LRC_TAG.sub("", raw).strip()
        if not text or _CREDIT_LINE.match(text):
            continue
        if _normalize(text):
            lines.append(text)
    return lines


def search_lrclib(query: str, limit: int = 5) -> list[OnlineSongResult]:
    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode({"q": query})
    try:
        data = _http_get_json(url)
    except Exception:
        return []
    if not isinstance(data, list):
        return []
    results: list[OnlineSongResult] = []
    for item in data[: limit * 2]:
        if not isinstance(item, dict):
            continue
        synced = (item.get("syncedLyrics") or "").strip()
        plain = (item.get("plainLyrics") or "").strip()
        lyrics = synced or plain
        if not lyrics:
            continue
        lines = _extract_lyric_lines(lyrics)
        results.append(
            OnlineSongResult(
                song_id=f"lrclib:{item.get('id', '')}",
                title=str(item.get("trackName") or item.get("name") or "").strip(),
                artist=str(item.get("artistName") or "").strip(),
                source="lrclib",
                has_lrc=bool(synced),
                score=0.55 if synced else 0.45,
                duration=float(item.get("duration") or 0.0),
                preview=lines[0][:40] if lines else "",
                lyrics_text=lyrics,
            )
        )
        if len(results) >= limit:
            break
    return results


def _netease_fetch_lrc(song_id: int) -> str:
    url = f"https://music.163.com/api/song/lyric?id={int(song_id)}&lv=1&kv=1&tv=-1"
    try:
        data = _http_get_json(url, headers={"Referer": "https://music.163.com/"}, timeout=4.5)
    except Exception:
        return ""
    if not isinstance(data, dict):
        return ""
    return str(((data.get("lrc") or {}).get("lyric")) or "").strip()


def search_netease(query: str, limit: int = 5) -> list[OnlineSongResult]:
    results: list[OnlineSongResult] = []
    seen_ids: set[int] = set()
    for search_type in (1006, 1):
        if len(results) >= limit:
            break
        params = urllib.parse.urlencode({"s": query, "type": search_type, "limit": limit, "offset": 0})
        url = f"https://music.163.com/api/search/get?{params}"
        try:
            data = _http_get_json(url, headers={"Referer": "https://music.163.com/"}, timeout=5.0)
        except Exception:
            continue
        songs = ((data.get("result") or {}).get("songs")) if isinstance(data, dict) else None
        if not isinstance(songs, list):
            continue
        for song in songs:
            if not isinstance(song, dict):
                continue
            sid = song.get("id")
            if not isinstance(sid, int) or sid in seen_ids:
                continue
            seen_ids.add(sid)
            title = str(song.get("name") or "").strip()
            artists = song.get("artists") or []
            artist = " / ".join(str(a.get("name", "")).strip() for a in artists if isinstance(a, dict) and a.get("name"))
            dur = float(song.get("duration") or 0.0) / 1000.0
            if not title:
                continue
            results.append(
                OnlineSongResult(
                    song_id=f"netease:{sid}",
                    title=title,
                    artist=artist,
                    source="netease",
                    has_lrc=True,
                    score=0.55 if search_type == 1006 else 0.50,
                    duration=round(dur, 1),
                    preview="",
                    lyrics_text="",
                )
            )
            if len(results) >= limit:
                break
    return results


def search_kugou(query: str, limit: int = 4) -> list[OnlineSongResult]:
    params = urllib.parse.urlencode({"ver": 1, "man": "yes", "client": "pc", "keyword": query, "duration": ""})
    url = f"https://krcs.kugou.com/search?{params}"
    try:
        data = _http_get_json(url, timeout=5.0)
    except Exception:
        return []
    candidates = data.get("candidates") if isinstance(data, dict) else None
    if not isinstance(candidates, list):
        return []
    results: list[OnlineSongResult] = []
    for item in candidates[:limit]:
        if not isinstance(item, dict):
            continue
        cid = item.get("id")
        accesskey = item.get("accesskey")
        if not cid or not accesskey:
            continue
        dur = float(item.get("duration") or 0.0) / 1000.0
        results.append(
            OnlineSongResult(
                song_id=f"kugou:{cid}:{accesskey}",
                title=str(item.get("song") or "").strip(),
                artist=str(item.get("singer") or "").strip(),
                source="kugou",
                has_lrc=True,
                score=0.50,
                duration=round(dur, 1),
                preview="",
                lyrics_text="",
            )
        )
    return results


def _kugou_fetch_lrc(cid: str, accesskey: str) -> str:
    params = urllib.parse.urlencode(
        {"ver": 1, "client": "pc", "id": cid, "accesskey": accesskey, "fmt": "lrc", "charset": "utf8"}
    )
    url = f"https://lyrics.kugou.com/download?{params}"
    try:
        data = _http_get_json(url, timeout=4.5)
    except Exception:
        return ""
    encoded = data.get("content") if isinstance(data, dict) else ""
    if not encoded:
        return ""
    try:
        return base64.b64decode(encoded).decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def fetch_online_lyrics(song_id: str, existing_lyrics: str = "") -> str:
    if existing_lyrics and existing_lyrics.strip():
        return existing_lyrics.strip()
    if not song_id or ":" not in song_id:
        return ""
    source, rest = song_id.split(":", 1)
    if source == "netease":
        try:
            return _netease_fetch_lrc(int(rest))
        except ValueError:
            return ""
    if source == "kugou":
        parts = rest.split(":", 1)
        if len(parts) == 2:
            return _kugou_fetch_lrc(parts[0], parts[1])
    return ""


def _build_query_variants(raw_query: str) -> list[str]:
    """为唱歌识别结果生成多窗口检索词，避免局部 2~3 个错字让整个歌词搜不到。"""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\s]+", " ", (raw_query or "").strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return []
    compact = cleaned.replace(" ", "")
    variants = [cleaned[:22]]
    if len(compact) >= 10:
        # 前半句、后半句、中间句切片，覆盖错字分布在开头或结尾的情况
        variants.append(compact[:7])
        variants.append(compact[-7:])
        if len(compact) >= 14:
            mid = len(compact) // 2
            variants.append(compact[max(0, mid - 4): mid + 4])
    seen = set()
    unique = []
    for v in variants:
        v = v.strip()
        if len(v) >= 2 and v not in seen:
            seen.add(v)
            unique.append(v)
    return unique[:4]


def _score_candidate_with_lyrics(item: OnlineSongResult, norm_query: str, language: str) -> OnlineSongResult:
    """拉取真实歌词并用音素+字面混合对齐重算真实匹配度。"""
    lrc = fetch_online_lyrics(item.song_id, item.lyrics_text)
    if lrc:
        item.lyrics_text = lrc
        item.has_lrc = bool(re.search(r"\[\d{1,3}:\d{1,2}", lrc))

    best = 0.0
    best_line = item.preview
    title_only = _normalize(item.title)
    title_norm = _normalize(f"{item.title}{item.artist}")
    if title_only and norm_query == title_only:
        best = max(best, 1.0)
    elif title_norm and (norm_query in title_norm or title_norm in norm_query):
        best = max(best, 0.90)
    elif title_norm:
        best = max(best, _align_score(title_norm, norm_query, language) * 0.85)

    lines = _extract_lyric_lines(item.lyrics_text)
    for idx, line in enumerate(lines):
        window = _normalize(line)
        if idx + 1 < len(lines):
            window = (window + _normalize(lines[idx + 1]))[:64]
        if not window:
            continue
        sc = _align_score(window, norm_query, language)
        # 仅 2~3 字极短查询时，歌词里偶然包含那两字的得分略低于歌名精确命中，避免“后来”被无关歌词抢占第 1 名。
        if len(norm_query) <= 4 and title_only != norm_query:
            sc *= 0.88
        if sc > best:
            best = sc
            best_line = line[:48]

    if item.has_lrc:
        best = min(1.0, best * 1.03)
    item.score = round(best, 3)
    item.preview = best_line
    return item


_NON_ORIGINAL_TAG = re.compile(
    r"(?:dj|remix|0\.\d+x|1\.\d+x|加速|降调|升调|伴奏|纯音乐|翻唱|烟嗓|女生版|男生版|live|现场版|演唱会)",
    re.IGNORECASE,
)


def _original_bonus(title: str) -> float:
    return 0.0 if _NON_ORIGINAL_TAG.search(title or "") else 0.04


def _duration_bonus(item_duration: float, target_duration: float) -> float:
    """伴奏播放中已知总时长时，时长差 <= 2.5 秒的版本显著加分，自动排除错版/Live版。"""
    if target_duration <= 10.0 or item_duration <= 10.0:
        return 0.0
    diff = abs(item_duration - target_duration)
    if diff <= 2.5:
        return 0.12
    if diff <= 6.0:
        return 0.05
    if diff >= 25.0:
        return -0.08
    return 0.0


def resolve_acr_matches_to_lyrics(acr_matches: list, target_duration: float = 0.0, limit: int = 5) -> list[dict]:
    """将 ACRCloud 识别出的哼唱/伴奏歌曲匹配自动拉取对应的带时间戳 LRC 歌词。"""
    if not acr_matches:
        return []

    def fetch_one(match) -> dict | None:
        query = f"{match.title} {match.artist}".strip() if match.artist else match.title
        want_dur = match.duration_seconds or target_duration
        found: list[OnlineSongResult] = []
        for fn in (search_netease, search_lrclib, search_kugou):
            try:
                found.extend(fn(query, limit=3))
            except Exception:
                continue
        if not found:
            return None
        # 选择标题最匹配、且总时长最贴近识别结果（或当前伴奏）且带 LRC 的版本
        norm_title = _normalize(match.title)
        norm_artist = _normalize(match.artist)
        best_item = None
        best_rank = -1.0
        for cand in found:
            ct = _normalize(cand.title)
            ca = _normalize(cand.artist)
            t_score = 1.0 if (norm_title and norm_title == ct) else (0.85 if (norm_title and norm_title in ct) else 0.5)
            a_score = 0.12 if (norm_artist and norm_artist in ca) else 0.0
            rank = t_score + a_score + _original_bonus(cand.title) + _duration_bonus(cand.duration, want_dur) + (0.08 if cand.has_lrc else 0.0)
            if rank > best_rank:
                best_rank = rank
                best_item = cand
        if best_item is None:
            return None
        lrc = fetch_online_lyrics(best_item.song_id, best_item.lyrics_text)
        if lrc:
            best_item.lyrics_text = lrc
            best_item.has_lrc = bool(re.search(r"\[\d{1,3}:\d{1,2}", lrc))
        src_label = "ACRCloud伴奏" if match.match_type == "music" else "ACRCloud哼唱"
        lines = _extract_lyric_lines(best_item.lyrics_text)
        best_item.source = src_label
        best_item.score = round(min(1.0, max(0.85, match.score)), 3)
        best_item.preview = lines[0][:48] if lines else ""
        return best_item.to_dict()

    resolved: list[dict] = []
    with ThreadPoolExecutor(max_workers=min(5, len(acr_matches))) as pool:
        futures = [pool.submit(fetch_one, m) for m in acr_matches[:limit]]
        for fut in futures:
            try:
                res = fut.result()
                if res:
                    resolved.append(res)
            except Exception:
                continue
    return resolved[:limit]


def search_online_lyrics(query: str, limit: int = 6, language: str = "zh", target_duration: float = 0.0) -> list[dict]:
    """多窗口并发搜歌 + 真实 LRC 音素重排过滤，大幅提升唱歌识别错字场景的搜歌准确率。"""
    variants = _build_query_variants(query)
    if not variants:
        return []
    norm_query = _normalize(query)[:36]

    # 1. 多窗口 + 多源并发拉取候选池
    tasks = []
    for idx, q in enumerate(variants):
        tasks.append((search_netease, q, 4 if idx == 0 else 3))
        if idx < 2:
            tasks.append((search_lrclib, q, 3))
            tasks.append((search_kugou, q, 3))

    raw_pool: list[OnlineSongResult] = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(fn, q, lim) for fn, q, lim in tasks]
        for fut in as_completed(futures):
            try:
                raw_pool.extend(fut.result())
            except Exception:
                continue

    dedup: dict[tuple[str, str], OnlineSongResult] = {}
    for item in raw_pool:
        key = (item.title.lower(), item.artist.lower())
        existing = dedup.get(key)
        if existing is None or (item.has_lrc, bool(item.lyrics_text), item.score) > (
            existing.has_lrc, bool(existing.lyrics_text), existing.score,
        ):
            dedup[key] = item

    candidates = list(dedup.values())[:10]
    if not candidates:
        return []

    # 2. 并发拉取候选真实歌词并用音素对齐重排，剔除毫不相干的误命中！
    reranked: list[OnlineSongResult] = []
    with ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
        futures = [pool.submit(_score_candidate_with_lyrics, item, norm_query, language) for item in candidates]
        for fut in as_completed(futures):
            try:
                reranked.append(fut.result())
            except Exception:
                continue

    reranked.sort(
        key=lambda item: (
            round(item.score + _original_bonus(item.title) + _duration_bonus(item.duration, target_duration), 3),
            item.score,
            item.has_lrc,
        ),
        reverse=True,
    )
    # 优先返回高置信度（>=0.45）结果；若不足 5 首则补齐次优候选（>=0.28 或前 limit 首），确保用户有充足的 5 个可选候选。
    strong = [item for item in reranked if item.score >= 0.45]
    if len(strong) < limit:
        for item in reranked:
            if item not in strong and (item.score >= 0.28 or len(strong) < min(limit, len(reranked))):
                strong.append(item)
            if len(strong) >= limit:
                break
    final_list = strong[:limit]
    return [item.to_dict() for item in final_list]
