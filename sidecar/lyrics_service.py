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
import html
import json
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

_USER_AGENTS = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 Edg/126.0.0.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:127.0) Gecko/20100101 Firefox/127.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36",
)
USER_AGENT = _USER_AGENTS[0]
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
    album: str = ""
    preview: str = ""
    lyrics_text: str = ""
    source_rank: int = 99

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("source_rank", None)
        return d


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: float = HTTP_TIMEOUT, retries: int = 1):
    last_exc = None
    for attempt in range(max(1, retries + 1)):
        req_headers = {
            "User-Agent": random.choice(_USER_AGENTS),
            "Accept": "application/json, text/plain, */*",
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
        }
        if headers:
            req_headers.update(headers)
        request = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", errors="replace")
            return json.loads(raw)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code in (429, 502, 503, 504) and attempt < retries:
                time.sleep(0.35 * (attempt + 1) + random.uniform(0.05, 0.2))
                continue
            raise
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.25 * (attempt + 1))
                continue
            raise
    raise last_exc  # pragma: no cover


def _extract_lyric_lines(lrc_or_text: str, title: str = "", artist: str = "") -> list[str]:
    norm_title = _normalize(title)
    norm_artist = _normalize(artist)
    lines = []
    for raw in (lrc_or_text or "").splitlines():
        text = _LRC_TAG.sub("", raw).strip()
        if not text or _CREDIT_LINE.match(text):
            continue
        nt = _normalize(text)
        if not nt:
            continue
        # 跳过 LRC 开头常见的“歌名 - 歌手”或纯歌名标题头行，避免把标题头误当第一句歌词
        if not lines and norm_title:
            if nt == norm_title:
                continue
            if norm_artist and (nt == norm_title + norm_artist or nt == norm_artist + norm_title):
                continue
            if " - " in text and norm_title in nt and len(nt) <= len(norm_title) + len(norm_artist) + 12:
                continue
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
        title = str(item.get("trackName") or item.get("name") or "").strip()
        artist = str(item.get("artistName") or "").strip()
        album = str(item.get("albumName") or "").strip()
        lines = _extract_lyric_lines(lyrics, title=title, artist=artist)
        results.append(
            OnlineSongResult(
                song_id=f"lrclib:{item.get('id', '')}",
                title=title,
                artist=artist,
                source="lrclib",
                has_lrc=bool(synced),
                score=0.55 if synced else 0.45,
                duration=float(item.get("duration") or 0.0),
                album=album,
                preview=lines[0][:40] if lines else "",
                lyrics_text=lyrics,
                source_rank=len(results),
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
    """优先调用网易云单曲搜索(type=1，按热度排序保证原唱靠前)，歌词长查询时补充歌词搜索(type=1006)。"""
    results: list[OnlineSongResult] = []
    seen_ids: set[int] = set()
    norm_q = _normalize(query)
    # 始终先查 type=1（单曲名/歌手热门排序），再按需补充 type=1006（歌词全文检索）
    search_plan: list[tuple[int, int, int]] = [(1, limit, 0)]
    if len(norm_q) >= 5:
        search_plan.append((1006, min(limit, 4), 10))
    for search_type, fetch_lim, rank_offset in search_plan:
        params = urllib.parse.urlencode({"s": query, "type": search_type, "limit": fetch_lim, "offset": 0})
        url = f"https://music.163.com/api/search/get?{params}"
        try:
            data = _http_get_json(url, headers={"Referer": "https://music.163.com/"}, timeout=5.0)
        except Exception:
            continue
        songs = ((data.get("result") or {}).get("songs")) if isinstance(data, dict) else None
        if not isinstance(songs, list):
            continue
        added = 0
        for idx, song in enumerate(songs):
            if not isinstance(song, dict):
                continue
            sid = song.get("id")
            if not isinstance(sid, int) or sid in seen_ids:
                continue
            seen_ids.add(sid)
            title = str(song.get("name") or "").strip()
            artists = song.get("artists") or []
            artist = " / ".join(str(a.get("name", "")).strip() for a in artists if isinstance(a, dict) and a.get("name"))
            album = str(((song.get("album") or {}).get("name")) or "").strip()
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
                    score=0.55 if search_type == 1 else 0.50,
                    duration=round(dur, 1),
                    album=album,
                    preview="",
                    lyrics_text="",
                    source_rank=rank_offset + idx,
                )
            )
            added += 1
            if added >= fetch_lim:
                break
        # 若短查询且 type=1 没找到结果，兜底再查一次 type=1006
        if search_type == 1 and added == 0 and len(search_plan) == 1:
            search_plan.append((1006, limit, 10))
    return results


def search_kugou(query: str, limit: int = 4, target_duration: float = 0.0) -> list[OnlineSongResult]:
    def _query_kugou(dur_ms: str) -> list[OnlineSongResult]:
        params = urllib.parse.urlencode({"ver": 1, "man": "yes", "client": "pc", "keyword": query, "duration": dur_ms})
        url = f"https://krcs.kugou.com/search?{params}"
        try:
            data = _http_get_json(url, timeout=5.0)
        except Exception:
            return []
        candidates = data.get("candidates") if isinstance(data, dict) else None
        if not isinstance(candidates, list):
            return []
        items: list[OnlineSongResult] = []
        for item in candidates[: max(limit * 3, 12)]:
            if not isinstance(item, dict):
                continue
            cid = item.get("id")
            accesskey = item.get("accesskey")
            if not cid or not accesskey:
                continue
            dur = float(item.get("duration") or 0.0) / 1000.0
            album = str(item.get("albumname") or item.get("album") or "").strip()
            items.append(
                OnlineSongResult(
                    song_id=f"kugou:{cid}:{accesskey}",
                    title=str(item.get("song") or "").strip(),
                    artist=str(item.get("singer") or "").strip(),
                    source="kugou",
                    has_lrc=True,
                    score=0.50,
                    duration=round(dur, 1),
                    album=album,
                    preview="",
                    lyrics_text="",
                    source_rank=len(items),
                )
            )
        return items

    dur_param = str(int(round(target_duration * 1000))) if target_duration and target_duration > 10.0 else ""
    raw_items = _query_kugou(dur_param)
    if not raw_items:
        time.sleep(0.2)
        raw_items = _query_kugou(dur_param or "240000")
    # 酷狗歌词库不传 duration 时有时会全部返回 30~45 秒铃声片段；若未找到 >=60s 完整版，用 240000ms 重查完整曲目
    if not any(x.duration >= 60.0 for x in raw_items) and not dur_param:
        full_items = _query_kugou("240000")
        if full_items:
            raw_items = full_items + raw_items
    # 完整歌曲（>=60s）优先于超短铃声/高潮片段（<60s），保持原相对顺序
    raw_items.sort(key=lambda x: (0 if (x.duration <= 0.0 or x.duration >= 60.0) else 1, x.source_rank))
    for i, it in enumerate(raw_items[:limit]):
        it.source_rank = i
    return raw_items[:limit]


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


def _qqmusic_batch_enrich(items: list[OnlineSongResult]) -> None:
    """用单次 u.y.qq.com/cgi-bin/musicu.fcg 批量请求补全 QQ 音乐候选的专辑名与精确时长（约 150~220ms）。"""
    mids = []
    for it in items:
        if it.song_id.startswith("qqmusic:"):
            mid = it.song_id.split(":", 1)[1].strip()
            if mid and (not it.album or it.duration <= 0.0):
                mids.append((mid, it))
    if not mids:
        return
    req_body = {
        f"s_{i}": {
            "method": "get_song_detail_yqq",
            "module": "music.pf_song_detail_svr",
            "param": {"song_mid": mid},
        }
        for i, (mid, _it) in enumerate(mids[:8])
    }
    try:
        raw_body = json.dumps(req_body, separators=(",", ":")).encode("utf-8")
        req = urllib.request.Request(
            "https://u.y.qq.com/cgi-bin/musicu.fcg",
            data=raw_body,
            headers={
                "User-Agent": random.choice(_USER_AGENTS),
                "Referer": "https://y.qq.com/",
                "Origin": "https://y.qq.com",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        if not isinstance(data, dict):
            return
        for i, (_mid, it) in enumerate(mids[:8]):
            ti = ((data.get(f"s_{i}") or {}).get("data") or {}).get("track_info") or {}
            if not isinstance(ti, dict):
                continue
            alb = html.unescape(str(((ti.get("album") or {}).get("name")) or "").strip())
            if alb and not it.album:
                it.album = alb
            iv = float(ti.get("interval") or 0.0)
            if iv > 0.0 and it.duration <= 0.0:
                it.duration = round(iv, 1)
            singers = ti.get("singer") or []
            if isinstance(singers, list) and singers:
                full_art = " / ".join(
                    html.unescape(str(s.get("name", "")).strip())
                    for s in singers
                    if isinstance(s, dict) and s.get("name")
                )
                if full_art:
                    it.artist = full_art
    except Exception:
        pass


def search_qqmusic(query: str, limit: int = 5) -> list[OnlineSongResult]:
    """优先使用毫秒级 smartbox_new + 单次 musicu.fcg 批量补全精确专辑/时长（~300ms），无结果时再回退 client_search_cp。"""
    results: list[OnlineSongResult] = []
    seen_mids: set[str] = set()

    params = urllib.parse.urlencode({"key": query, "format": "json"})
    url = f"https://c.y.qq.com/splcloud/fcgi-bin/smartbox_new.fcg?{params}"
    try:
        data = _http_get_json(url, headers={"Referer": "https://y.qq.com/"}, timeout=2.5, retries=0)
        songs = (((data.get("data") or {}).get("song") or {}).get("itemlist")) if isinstance(data, dict) else None
        if isinstance(songs, list):
            for item in songs:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("mid") or "").strip()
                title = html.unescape(str(item.get("name") or "").strip())
                artist = html.unescape(str(item.get("singer") or "").strip())
                album = html.unescape(str(item.get("album") or item.get("albumname") or "").strip())
                if not mid or not title or mid in seen_mids:
                    continue
                seen_mids.add(mid)
                results.append(
                    OnlineSongResult(
                        song_id=f"qqmusic:{mid}",
                        title=title,
                        artist=artist,
                        source="qqmusic",
                        has_lrc=True,
                        score=0.55,
                        duration=0.0,
                        album=album,
                        preview="",
                        lyrics_text="",
                        source_rank=len(results),
                    )
                )
                if len(results) >= limit:
                    break
    except Exception:
        pass

    if results:
        _qqmusic_batch_enrich(results)
        return results

    try:
        params2 = urllib.parse.urlencode({"w": query, "format": "json", "n": max(limit, 6), "p": 1})
        url2 = f"https://c.y.qq.com/soso/fcgi-bin/client_search_cp?{params2}"
        data2 = _http_get_json(url2, headers={"Referer": "https://y.qq.com/", "Origin": "https://y.qq.com"}, timeout=2.5, retries=0)
        songs2 = (((data2.get("data") or {}).get("song") or {}).get("list")) if isinstance(data2, dict) else None
        if isinstance(songs2, list):
            for item in songs2:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("songmid") or "").strip()
                title = html.unescape(str(item.get("songname") or "").strip())
                singers = item.get("singer") or []
                artist = " / ".join(
                    html.unescape(str(s.get("name", "")).strip())
                    for s in singers
                    if isinstance(s, dict) and s.get("name")
                )
                dur = float(item.get("interval") or 0.0)
                album = html.unescape(str(item.get("albumname") or "").strip())
                if not mid or not title or mid in seen_mids:
                    continue
                seen_mids.add(mid)
                results.append(
                    OnlineSongResult(
                        song_id=f"qqmusic:{mid}",
                        title=title,
                        artist=artist,
                        source="qqmusic",
                        has_lrc=True,
                        score=0.55,
                        duration=round(dur, 1),
                        album=album,
                        preview="",
                        lyrics_text="",
                        source_rank=len(results),
                    )
                )
                if len(results) >= limit:
                    break
    except Exception:
        pass

    return results


def _qqmusic_fetch_lrc(songmid: str) -> str:
    params = urllib.parse.urlencode({"songmid": songmid, "format": "json", "nobase64": 0})
    url = f"https://c.y.qq.com/lyric/fcgi-bin/fcg_query_lyric_new.fcg?{params}"
    try:
        data = _http_get_json(url, headers={"Referer": "https://y.qq.com/"}, timeout=4.5)
    except Exception:
        return ""
    encoded = data.get("lyric") if isinstance(data, dict) else ""
    if not encoded:
        return ""
    try:
        decoded = base64.b64decode(encoded).decode("utf-8", errors="replace")
        return html.unescape(decoded).strip()
    except Exception:
        return ""


_MIGU_LYRIC_URL_CACHE: dict[str, str] = {}
_LRC_TS_RE = re.compile(r"\[(\d{1,3}):(\d{1,2})(?:[.:](\d{1,3}))?\]")


def _estimate_duration_from_lrc(lrc: str) -> float:
    best = 0.0
    for m in _LRC_TS_RE.finditer(lrc or ""):
        try:
            sec = int(m.group(1)) * 60 + int(m.group(2))
            if sec > best:
                best = float(sec)
        except Exception:
            continue
    return round(best, 1)


def search_migu(query: str, limit: int = 5) -> list[OnlineSongResult]:
    """通过咪咕音乐官方搜索接口检索单曲，提取版权 ID、歌手、专辑与直连 LRC 歌词地址。"""
    params = urllib.parse.urlencode(
        {
            "text": query,
            "pageNo": 1,
            "pageSize": max(limit * 2, 8),
            "searchSwitch": json.dumps({"song": 1}, separators=(",", ":")),
        }
    )
    url = f"https://pd.musicapp.migu.cn/MIGUM3.0/v1.0/content/search_all.do?{params}"
    try:
        data = _http_get_json(
            url,
            headers={"Referer": "https://music.migu.cn/", "channel": "0146921"},
            timeout=3.5,
            retries=0,
        )
    except Exception:
        return []
    songs = (((data.get("songResultData") or {}).get("result")) if isinstance(data, dict) else None)
    if not isinstance(songs, list):
        return []
    results: list[OnlineSongResult] = []
    seen_ids: set[str] = set()
    for item in songs:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("copyrightId") or item.get("id") or "").strip()
        title = html.unescape(str(item.get("name") or "").strip())
        if not cid or not title or cid in seen_ids:
            continue
        seen_ids.add(cid)
        singers = item.get("singers") or []
        artist = " / ".join(
            html.unescape(str(s.get("name", "")).strip())
            for s in singers
            if isinstance(s, dict) and s.get("name")
        )
        albums = item.get("albums") or []
        album = ""
        if isinstance(albums, list) and albums and isinstance(albums[0], dict):
            album = html.unescape(str(albums[0].get("name") or "").strip())
        lyric_url = str(item.get("lyricUrl") or "").strip()
        if lyric_url.startswith(("http://", "https://")):
            _MIGU_LYRIC_URL_CACHE[cid] = lyric_url
        dur = 0.0
        for dk in ("duration", "length", "songTime"):
            raw_d = item.get(dk)
            if raw_d:
                try:
                    val = float(raw_d)
                    dur = val / 1000.0 if val > 1800 else val
                    break
                except Exception:
                    pass
        results.append(
            OnlineSongResult(
                song_id=f"migu:{cid}",
                title=title,
                artist=artist,
                source="migu",
                has_lrc=bool(lyric_url),
                score=0.52,
                duration=round(dur, 1),
                album=album,
                preview="",
                lyrics_text="",
                source_rank=len(results),
            )
        )
        if len(results) >= limit:
            break
    return results


def _migu_fetch_lrc(cid: str) -> str:
    lrc_url = _MIGU_LYRIC_URL_CACHE.get(cid.strip(), "")
    if not lrc_url:
        return ""
    try:
        req = urllib.request.Request(
            lrc_url,
            headers={"User-Agent": random.choice(_USER_AGENTS), "Referer": "https://music.migu.cn/"},
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            return resp.read().decode("utf-8", errors="replace").strip()
    except Exception:
        return ""


def search_kuwo(query: str, limit: int = 5) -> list[OnlineSongResult]:
    """通过酷我音乐官方搜索接口检索单曲，提取歌曲 ID、歌手、专辑与精确时长。"""
    params = urllib.parse.urlencode(
        {
            "client": "kt",
            "all": query,
            "pn": 0,
            "rn": max(limit * 2, 8),
            "uid": 794762570,
            "ver": "kwplayer_ar_9.2.2.1",
            "vipver": 1,
            "show_copyright_off": 1,
            "newver": 1,
            "ft": "music",
            "cluster": 0,
            "strategy": 2012,
            "encoding": "utf8",
            "rformat": "json",
            "vermerge": 1,
            "mobi": 1,
            "issubtitle": 1,
        }
    )
    url = f"http://search.kuwo.cn/r.s?{params}"
    try:
        data = _http_get_json(url, timeout=3.5, retries=0)
    except Exception:
        return []
    abslist = data.get("abslist") if isinstance(data, dict) else None
    if not isinstance(abslist, list):
        return []
    results: list[OnlineSongResult] = []
    seen_ids: set[str] = set()
    for item in abslist:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("DC_TARGETID") or str(item.get("MUSICRID") or "").replace("MUSIC_", "")).strip()
        title = html.unescape(str(item.get("NAME") or item.get("SONGNAME") or "").strip())
        if not rid or not title or rid in seen_ids:
            continue
        seen_ids.add(rid)
        artist = html.unescape(str(item.get("ARTIST") or "").replace("&", " / ").strip())
        album = html.unescape(str(item.get("ALBUM") or "").strip())
        try:
            dur = float(item.get("DURATION") or 0.0)
        except Exception:
            dur = 0.0
        results.append(
            OnlineSongResult(
                song_id=f"kuwo:{rid}",
                title=title,
                artist=artist,
                source="kuwo",
                has_lrc=True,
                score=0.53,
                duration=round(dur, 1),
                album=album,
                preview="",
                lyrics_text="",
                source_rank=len(results),
            )
        )
        if len(results) >= limit:
            break
    return results


def _kuwo_fetch_lrc(rid: str) -> str:
    url = f"https://kuwo.cn/openapi/v1/www/lyric/getlyric?musicId={urllib.parse.quote(rid.strip())}"
    try:
        data = _http_get_json(url, headers={"Referer": "https://www.kuwo.cn/"}, timeout=4.0, retries=0)
    except Exception:
        return ""
    lrclist = ((data.get("data") or {}).get("lrclist")) if isinstance(data, dict) else None
    if not isinstance(lrclist, list) or not lrclist:
        return ""
    out: list[str] = []
    for row in lrclist:
        if not isinstance(row, dict):
            continue
        text = str(row.get("lineLyric") or "").strip()
        if not text:
            continue
        try:
            sec = max(0.0, float(row.get("time") or 0.0))
        except Exception:
            sec = 0.0
        mm = int(sec // 60)
        ss = sec - mm * 60
        out.append(f"[{mm:02d}:{ss:05.2f}]{text}")
    return "\n".join(out)


def fetch_online_lyrics(song_id: str, existing_lyrics: str = "") -> str:
    if existing_lyrics and existing_lyrics.strip():
        return existing_lyrics.strip()
    if not song_id or ":" not in song_id:
        return ""
    source, rest = song_id.split(":", 1)
    if source == "qqmusic":
        return _qqmusic_fetch_lrc(rest.strip())
    if source == "netease":
        try:
            return _netease_fetch_lrc(int(rest))
        except ValueError:
            return ""
    if source == "kugou":
        parts = rest.split(":", 1)
        if len(parts) == 2:
            return _kugou_fetch_lrc(parts[0], parts[1])
    if source == "kuwo":
        return _kuwo_fetch_lrc(rest.strip())
    if source == "migu":
        return _migu_fetch_lrc(rest.strip())
    return ""


_ACC_SUFFIX_RE = re.compile(
    r"[\(\（\[【]\s*(?:原版|完整版|KTV版|现场版|高清|消音|纯|女生|男生|吉他|钢琴)?\s*伴奏[^)\）\]】]*[\)\）\]】]|\s+伴奏\s*$",
    re.IGNORECASE,
)


def strip_accompaniment_suffix(title: str) -> str:
    cleaned = _ACC_SUFFIX_RE.sub("", (title or "").strip()).strip(" -—–")
    return cleaned or (title or "").strip()


def build_lx_music_info(
    song_id: str,
    title: str,
    artist: str = "",
    duration: float = 0.0,
    album: str = "",
) -> tuple[str, dict]:
    """将 Voice Prompter 歌曲标识转换为 LX Music 标准自定义源的 (platform, musicInfo)。"""
    source = ""
    rest = ""
    if song_id and ":" in song_id:
        source, rest = song_id.split(":", 1)
    source = source.strip().lower()
    rest = rest.strip()
    mm = int(max(0.0, float(duration or 0.0)) // 60)
    ss = int(max(0.0, float(duration or 0.0)) % 60)
    interval = f"{mm:02d}:{ss:02d}" if duration and duration > 0 else "00:00"
    if source == "qqmusic":
        return "tx", {
            "source": "tx",
            "id": rest,
            "songmid": rest,
            "name": title,
            "singer": artist,
            "albumName": album,
            "interval": interval,
        }
    if source == "netease":
        return "wy", {
            "source": "wy",
            "id": rest,
            "songmid": rest,
            "name": title,
            "singer": artist,
            "albumName": album,
            "interval": interval,
        }
    if source == "kugou":
        cid = rest.split(":", 1)[0]
        return "kg", {
            "source": "kg",
            "id": cid,
            "songmid": cid,
            "hash": cid,
            "name": title,
            "singer": artist,
            "albumName": album,
            "interval": interval,
        }
    if source == "kuwo":
        return "kw", {
            "source": "kw",
            "id": rest,
            "songmid": rest,
            "name": title,
            "singer": artist,
            "albumName": album,
            "interval": interval,
        }
    if source == "migu":
        return "mg", {
            "source": "mg",
            "id": rest,
            "songmid": rest,
            "copyrightId": rest,
            "name": title,
            "singer": artist,
            "albumName": album,
            "interval": interval,
        }
    return source, {
        "source": source,
        "id": rest,
        "songmid": rest,
        "name": title,
        "singer": artist,
        "albumName": album,
        "interval": interval,
    }


def resolve_direct_fallback_audio_url(song_id: str, timeout: float = 5.0) -> str:
    """免登录兜底：检测网易云公开外链是否返回真实音频流（过滤 404 HTML 页）。"""
    if not song_id or not song_id.startswith("netease:"):
        return ""
    sid = song_id.split(":", 1)[1].strip()
    if not sid.isdigit():
        return ""
    outer = f"https://music.163.com/song/media/outer/url?id={sid}.mp3"
    try:
        req = urllib.request.Request(
            outer,
            headers={"User-Agent": USER_AGENT, "Referer": "https://music.163.com/"},
            method="HEAD",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ct = str(resp.headers.get("Content-Type") or "").lower()
            final_url = resp.geturl() or outer
            if "audio/" in ct and "/404" not in final_url:
                return final_url
    except Exception:
        pass
    return ""


def fetch_lyrics_with_accompaniment_fallback(
    song_id: str,
    title: str = "",
    artist: str = "",
    existing_lyrics: str = "",
    sources: list[str] | tuple[str, ...] | None = None,
) -> str:
    """拉取歌词；若是纯伴奏条目本身无歌词，自动去除“伴奏”后缀匹配原曲 LRC（若指定平台则严格仅在该平台回退）。"""
    lrc = fetch_online_lyrics(song_id, existing_lyrics)
    if lrc:
        return lrc
    base_title = strip_accompaniment_suffix(title)
    if not base_title:
        return ""
    q = f"{base_title} {artist}".strip() if artist else base_title
    hits = search_online_lyrics(q, limit=4, sources=sources)
    for h in hits:
        txt = str(h.get("lyrics_text") or "").strip()
        if txt:
            return txt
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
        if len(v) >= 1 and v not in seen:
            seen.add(v)
            unique.append(v)
    return unique[:4]


_FIRST_LINE_MATCH_THRESHOLD = 0.55
_DEFAULT_SOURCES = ("qqmusic", "netease", "kugou", "kuwo", "migu")
_SOURCE_ALIASES = {
    "qq": "qqmusic",
    "tx": "qqmusic",
    "qqmusic": "qqmusic",
    "qq音乐": "qqmusic",
    "腾讯": "qqmusic",
    "腾讯音乐": "qqmusic",
    "netease": "netease",
    "wy": "netease",
    "网易云": "netease",
    "网易云音乐": "netease",
    "kugou": "kugou",
    "kg": "kugou",
    "酷狗": "kugou",
    "酷狗音乐": "kugou",
    "kuwo": "kuwo",
    "kw": "kuwo",
    "酷我": "kuwo",
    "酷我音乐": "kuwo",
    "migu": "migu",
    "mg": "migu",
    "咪咕": "migu",
    "咪咕音乐": "migu",
}


def normalize_sources(sources: list[str] | tuple[str, ...] | None) -> list[str]:
    if not sources:
        return list(_DEFAULT_SOURCES)
    out: list[str] = []
    for raw in sources:
        key = _SOURCE_ALIASES.get(str(raw or "").strip().lower())
        if key and key not in out:
            out.append(key)
    return out or list(_DEFAULT_SOURCES)


def _fetch_and_score_first_line(
    item: OnlineSongResult,
    norm_query: str,
    language: str,
    raw_query: str = "",
) -> tuple[OnlineSongResult, float, float, list[str], str]:
    """拉取真实 LRC 并仅计算歌名分与第一行歌词匹配分（默认优先第一行，不提前混入全文）。"""
    lrc = fetch_online_lyrics(item.song_id, item.lyrics_text)
    if lrc:
        item.lyrics_text = lrc
        item.has_lrc = bool(re.search(r"\[\d{1,3}:\d{1,2}", lrc))
        if item.duration <= 0.0 and item.has_lrc:
            est = _estimate_duration_from_lrc(lrc)
            if est > 0.0:
                item.duration = est

    title_score = _title_artist_match_score(norm_query, item.title, item.artist, language, raw_query=raw_query)

    lines = _extract_lyric_lines(item.lyrics_text, title=item.title, artist=item.artist)
    first_line_score = 0.0
    first_preview = lines[0][:48] if lines else item.preview
    if lines and len(norm_query) >= 2:
        line0 = _normalize(lines[0])
        if line0:
            first_line_score = _align_score(line0, norm_query, language)
        # 若查询跨过第一行延展到第二行，同时比对“第一行+第二行”开头，避免长句截断吃亏
        if len(lines) >= 2 and len(norm_query) > len(line0):
            win01 = (line0 + _normalize(lines[1]))[:64]
            if win01:
                first_line_score = max(first_line_score, _align_score(win01, norm_query, language))

    return item, title_score, first_line_score, lines, first_preview


def _score_full_text_fallback(lines: list[str], norm_query: str, language: str, title_only: str) -> tuple[float, str]:
    """仅当所有候选均未命中第一行歌词时，才回退到全文逐句匹配。"""
    if len(norm_query) < 2:
        return 0.0, ""
    best = 0.0
    best_line = ""
    for idx, line in enumerate(lines):
        window = _normalize(line)
        if idx + 1 < len(lines):
            window = (window + _normalize(lines[idx + 1]))[:64]
        if not window:
            continue
        sc = _align_score(window, norm_query, language)
        if len(norm_query) <= 4 and title_only != norm_query:
            sc *= 0.88
        if sc > best:
            best = sc
            best_line = line[:48]
    return best, best_line


def _score_candidate_with_lyrics(item: OnlineSongResult, norm_query: str, language: str) -> OnlineSongResult:
    """兼容单首评分入口：优先第一行歌词与歌名，未命中时再回退全文。"""
    item, title_score, first_score, lines, first_preview = _fetch_and_score_first_line(item, norm_query, language)
    best = max(title_score, first_score)
    best_line = first_preview
    if first_score < _FIRST_LINE_MATCH_THRESHOLD:
        full_sc, full_line = _score_full_text_fallback(lines, norm_query, language, _normalize(item.title))
        if full_sc > best:
            best = full_sc
            best_line = full_line or best_line
    if item.has_lrc:
        best = min(1.0, best * 1.03)
    item.score = round(best, 3)
    item.preview = best_line
    return item


_ARTIST_SPLIT_RE = re.compile(r"[/、,&，+]+")
_SOURCE_AUTHORITY = {
    "qqmusic": 0.03,
    "netease": 0.025,
    "kuwo": 0.02,
    "migu": 0.018,
    "kugou": 0.012,
}

_STRUCT_SPLIT_RE = re.compile(r"[\(\（\[【\-—–]")


def _split_structural_title(title: str) -> tuple[str, str]:
    """纯结构拆分歌名：仅按括号/破折号等标点结构拆出 (主标题归一化, 附加后缀归一化)，零词表硬编码。"""
    raw = (title or "").strip()
    full_norm = _normalize(raw)
    if not full_norm:
        return "", ""
    parts = _STRUCT_SPLIT_RE.split(raw, maxsplit=1)
    base_norm = _normalize(parts[0])
    if not base_norm:
        return full_norm, ""
    if len(parts) == 1:
        return base_norm, ""
    rest_norm = _normalize(parts[1])
    return base_norm, rest_norm


def is_clean_bridge_candidate(
    target_title: str,
    target_artist: str,
    target_duration: float,
    cand: OnlineSongResult,
) -> bool:
    """纯算法跨平台桥接过滤（零词表硬编码）：仅依据时长一致性、标题结构紧凑度与歌手集合重合度拦截试听/错版/未请求变体。"""
    t_raw = (target_title or "").strip()
    c_raw = (cand.title or "").strip()
    if not t_raw or not c_raw:
        return False

    # 1. 纯数学时长一致性门禁：拒绝 <60s 短片段/试听以及与预期时长偏差超限的异版
    if target_duration >= 60.0 and cand.duration > 0.0:
        if cand.duration < 60.0:
            return False
        if abs(cand.duration - target_duration) > max(15.0, target_duration * 0.12):
            return False
    elif cand.duration > 0.0 and cand.duration < 60.0 and target_duration <= 0.0:
        return False

    # 2. 纯结构标题一致性与无多余附加限定检测（零关键词列表）：
    #    若目标歌名不含括号/破折号附加限定，而候选歌名额外带有括号/破折号限定（或多余后缀字符），说明其为未请求的变体版本
    t_base, t_qual = _split_structural_title(t_raw)
    c_base, c_qual = _split_structural_title(c_raw)
    t_full = _normalize(t_raw)
    c_full = _normalize(c_raw)

    if t_base and c_base and t_base != c_base:
        if not (len(t_base) >= 2 and (t_base in c_base or c_base in t_base)):
            return False

    if not t_qual and c_qual:
        # 仅当附加部分只是重复了目标歌手名时放行，其余任意未请求的附加限定一律拦截
        t_arts = _artist_tokens(target_artist)
        ok_art, rem = _strip_tokens_unordered(c_qual, t_arts) if t_arts else (False, c_qual)
        if not (ok_art and not rem):
            return False

    if t_qual and c_qual:
        # 目标本身带限定时（如用户点名某版本），候选限定必须覆盖目标限定且不引入冗长未请求内容
        if t_qual not in c_qual and c_qual not in t_qual:
            return False

    # 无括号但直接拼接多余前缀/后缀字符的紧凑度检查（允许长度比在紧凑范围内）
    if not t_qual and len(c_full) > len(t_full) + max(2, len(t_full) // 3):
        t_arts = _artist_tokens(target_artist)
        rem_after_t = c_full.replace(t_full, "", 1) if t_full in c_full else c_full
        ok_art, rem = _strip_tokens_unordered(rem_after_t, t_arts) if t_arts else (False, rem_after_t)
        if not (ok_art and not rem):
            return False

    # 3. 歌手集合重合度校验：指定歌手时必须命中目标歌手，且不得混入大量无关歌手
    t_arts = _artist_tokens(target_artist)
    c_arts = _artist_tokens(cand.artist)
    if t_arts and c_arts:
        matched = sum(1 for ta in t_arts if any(ta in ca or ca in ta for ca in c_arts))
        if matched == 0:
            return False
        if len(c_arts) > len(t_arts) + 1:
            return False
    return True


def fast_bridge_candidates(
    title: str,
    artist: str = "",
    target_duration: float = 0.0,
    platforms: tuple[str, ...] = ("qqmusic", "netease", "kuwo", "kugou", "migu"),
) -> list[OnlineSongResult]:
    """毫秒级并行元信息桥接：纯算法筛选（结构紧凑度 + 跨平台时长中位数离群剔除 + 歌手重合度），零词表硬编码。"""
    q = f"{title} {artist}".strip() if artist else (title or "").strip()
    if not q:
        return []
    fn_map = {
        "qqmusic": lambda: search_qqmusic(q, limit=4),
        "netease": lambda: search_netease(q, limit=4),
        "kuwo": lambda: search_kuwo(q, limit=4),
        "kugou": lambda: search_kugou(q, limit=4, target_duration=target_duration),
        "migu": lambda: search_migu(q, limit=4),
    }
    raw_hits: list[OnlineSongResult] = []
    with ThreadPoolExecutor(max_workers=len(platforms)) as pool:
        futs = [pool.submit(fn_map[p]) for p in platforms if p in fn_map]
        for fut in as_completed(futs):
            try:
                raw_hits.extend(fut.result())
            except Exception:
                continue

    clean = [c for c in raw_hits if is_clean_bridge_candidate(title, artist, target_duration, c)]

    # 当外部未提供 target_duration 时，用干净候选的跨平台时长中位数剔除离群试听/加长混音版（纯统计学算法）
    ref_dur = float(target_duration or 0.0)
    if ref_dur <= 10.0:
        valid_durs = sorted(c.duration for c in clean if c.duration >= 60.0)
        if len(valid_durs) >= 2:
            ref_dur = valid_durs[len(valid_durs) // 2]
            clean = [
                c for c in clean
                if c.duration <= 0.0 or abs(c.duration - ref_dur) <= max(20.0, ref_dur * 0.15)
            ]

    norm_q = _normalize(q)
    t_norm = _normalize(title)

    def _rank(c: OnlineSongResult):
        exact = 1 if _query_matches_title_and_artists_exact(norm_q, c.title, c.artist) else 0
        extra_chars = abs(len(_normalize(c.title)) - len(t_norm))
        dur_diff = abs(c.duration - ref_dur) if (ref_dur > 10.0 and c.duration > 10.0) else 25.0
        plat_pri = {"qqmusic": 4, "netease": 3, "kuwo": 2, "migu": 1, "kugou": 1}.get(c.source, 0)
        return (exact, -extra_chars, -round(dur_diff, 1), plat_pri, -c.source_rank)

    clean.sort(key=_rank, reverse=True)
    # 每个平台最多保留最佳 1 个，避免重复解析同一平台
    picked: list[OnlineSongResult] = []
    seen_plat: set[str] = set()
    for c in clean:
        if c.source not in seen_plat:
            seen_plat.add(c.source)
            picked.append(c)
    return picked


def _artist_tokens(artist: str) -> list[str]:
    """将平台返回的结构化歌手字段拆分为归一化歌手列表（用于顺序无关匹配与跨平台重合度统计）。"""
    parts = [_normalize(p) for p in _ARTIST_SPLIT_RE.split(artist or "")]
    seen: set[str] = set()
    out: list[str] = []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _strip_tokens_unordered(text: str, tokens: list[str]) -> tuple[bool, str]:
    """顺序无关地从 text 中逐个精确剥离 tokens（贪心按长度降序），返回 (是否全部剥离成功, 剩余字符)。"""
    rem = text
    for tok in sorted(tokens, key=len, reverse=True):
        if not tok:
            continue
        pos = rem.find(tok)
        if pos < 0:
            return False, rem
        rem = rem[:pos] + rem[pos + len(tok):]
    return True, rem


def _query_matches_title_and_artists_exact(norm_query: str, title: str, artist: str) -> bool:
    """判断查询词是否恰好由候选的歌名（+ 全部歌手，任意顺序/穿插）完整构成，无多余未请求歌手或后缀。"""
    t_norm = _normalize(title)
    if not t_norm or not norm_query:
        return False
    if norm_query == t_norm:
        return True
    arts = _artist_tokens(artist)
    if not arts:
        return False
    # 路径 1：先剥离歌名，再用歌手集合顺序无关地完整消耗剩余部分（如“朋友 李克勤 谭咏麟”、“你是我心内的一首歌 王力宏 Selina”匹配“王力宏 / 任家萱Selina”）
    pos = norm_query.find(t_norm)
    if pos >= 0:
        rest = norm_query[:pos] + norm_query[pos + len(t_norm):]
        if not rest:
            return True
        ok, leftover = _strip_tokens_unordered(rest, arts)
        if ok and not leftover:
            return True
        # 兼容歌手字段带中英双名（如“任家萱Selina”、“G.E.M.邓紫棋”）的情况：
        # 逐个尝试剥离“完全相等或作为子串落在某位歌手名中”的剩余片段
        if rest:
            rem = rest
            matched_arts = 0
            for tok in sorted(arts, key=len, reverse=True):
                if tok in rem:
                    rem = rem.replace(tok, "", 1)
                    matched_arts += 1
            if rem and len(rem) >= 2:
                for tok in arts:
                    if rem in tok:
                        rem = ""
                        matched_arts += 1
                        break
            if not rem and matched_arts >= len(arts):
                return True
    # 路径 2：先剥离全部歌手，再检查剩余部分是否恰好等于完整歌名（覆盖“朋友 谭咏麟 Live”匹配“朋友(Live)”的穿插顺序）
    ok_a, rem_after_arts = _strip_tokens_unordered(norm_query, arts)
    return bool(ok_a and rem_after_arts == t_norm)


def _title_artist_match_score(norm_query: str, title: str, artist: str, language: str, raw_query: str = "") -> float:
    """计算查询词与候选结构化 (title, artist) 的顺序无关综合匹配分（无任何词表硬编码）。"""
    t_norm = _normalize(title)
    arts = _artist_tokens(artist)
    if not t_norm or not norm_query:
        return 0.0
    if _query_matches_title_and_artists_exact(norm_query, title, artist):
        return 1.0
    if len(norm_query) == 1:
        base_struct = _normalize(re.split(r"[\(\（\[【\-—–]", title or "", maxsplit=1)[0])
        if base_struct == norm_query:
            return 0.88
        if t_norm.startswith(norm_query):
            return 0.58
        if norm_query in t_norm:
            return 0.42
        if any(norm_query in a for a in arts):
            return 0.35
        return 0.0
    full_len = len(t_norm) + sum(len(a) for a in arts)
    arts_joined = "".join(arts)
    # 1. 若用户以空格分隔输入多个检索词（如“光年之外 邓紫棋 Live”、“演员 薛之谦 Live”），
    #    按纯词元召回率 + 精确率评分（零词表硬编码：所有用户显式输入的词都必须尽量命中，缺词显著降分）。
    raw_tokens = [_normalize(tok) for tok in re.split(r"\s+", (raw_query or "").strip()) if _normalize(tok)]
    if len(raw_tokens) >= 2:
        meta_all = t_norm + arts_joined
        hit_cnt = 0
        matched_len = 0
        artist_field_hits = 0
        for tok in raw_tokens:
            if tok in t_norm:
                hit_cnt += 1
                matched_len += len(tok)
            elif tok in arts_joined:
                hit_cnt += 1
                matched_len += len(tok)
                artist_field_hits += 1
            elif tok in meta_all:
                hit_cnt += 1
                matched_len += len(tok)
        tok_recall = hit_cnt / len(raw_tokens)
        if tok_recall >= 0.99:
            precision = min(1.0, matched_len / max(1, full_len))
            # 词元全部命中时，歌手名落在 artist 字段的略优于仅出现在 title 里的翻唱标注
            art_field_bonus = 0.03 if artist_field_hits > 0 else 0.0
            return round(min(0.99, 0.84 + 0.12 * precision + art_field_bonus), 4)
        if tok_recall > 0.0:
            # 缺词的候选严格低于全部命中的候选
            return round(0.42 + 0.35 * tok_recall, 4)

    # 2. 无空格连写查询：尝试顺序无关覆盖歌名 + 尽可能多的歌手，并按精确率衡量紧凑度
    pos = norm_query.find(t_norm)
    if pos >= 0:
        rest = norm_query[:pos] + norm_query[pos + len(t_norm):]
        matched_chars = len(t_norm)
        rem = rest
        for tok in sorted(arts, key=len, reverse=True):
            p = rem.find(tok)
            if p >= 0:
                matched_chars += len(tok)
                rem = rem[:p] + rem[p + len(tok):]
        recall = matched_chars / max(1, len(norm_query))
        precision = matched_chars / max(1, full_len)
        if recall >= 0.85:
            return round(0.72 + 0.24 * precision, 4)
    title_norm = t_norm + arts_joined
    artist_title_norm = arts_joined + t_norm
    if len(norm_query) >= 2 and (norm_query in title_norm or norm_query in artist_title_norm):
        precision = len(norm_query) / max(1, len(title_norm))
        return round(0.70 + 0.22 * precision, 4)
    if len(t_norm) >= 3 and t_norm in norm_query and len(t_norm) >= len(norm_query) * 0.65:
        return 0.80
    return max(
        _align_score(title_norm, norm_query, language),
        _align_score(artist_title_norm, norm_query, language),
    ) * 0.80


def _duration_bonus(item_duration: float, target_duration: float) -> float:
    """伴奏播放中已知总时长时，时长差 <= 2.5 秒的版本显著加分；同时自然降权 <60s 的超短铃声/高潮片段。"""
    if 0.0 < item_duration < 60.0 and not (0.0 < target_duration < 60.0):
        return -0.25
    if target_duration <= 10.0 or item_duration <= 10.0:
        return 0.02 if item_duration >= 60.0 else 0.0
    diff = abs(item_duration - target_duration)
    if diff <= 2.5:
        return 0.14
    if diff <= 6.0:
        return 0.06
    if diff >= 25.0:
        return -0.08
    return 0.02


def resolve_acr_matches_to_lyrics(acr_matches: list, target_duration: float = 0.0, limit: int = 5) -> list[dict]:
    """将 ACRCloud 识别出的哼唱/伴奏歌曲匹配自动拉取对应的带时间戳 LRC 歌词。"""
    if not acr_matches:
        return []

    def fetch_one(match) -> dict | None:
        query = f"{match.title} {match.artist}".strip() if match.artist else match.title
        want_dur = match.duration_seconds or target_duration
        found: list[OnlineSongResult] = []
        for fn in (search_qqmusic, search_netease, search_kuwo, search_kugou, search_migu):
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
            rank = t_score + a_score + _duration_bonus(cand.duration, want_dur) + (0.08 if cand.has_lrc else 0.0)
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


def search_online_lyrics(
    query: str,
    limit: int = 6,
    language: str = "zh",
    target_duration: float = 0.0,
    sources: list[str] | tuple[str, ...] | None = None,
    accompaniment_only: bool = False,
) -> list[dict]:
    """多源并发搜歌 + 第一行优先重排（仅当无第一行命中时才回退全文匹配）。"""
    effective_query = (query or "").strip()
    if accompaniment_only and effective_query and "伴奏" not in effective_query:
        effective_query = f"{effective_query} 伴奏"
    variants = _build_query_variants(effective_query)
    if not variants:
        return []
    norm_query = _normalize(effective_query)[:36]
    active_sources = normalize_sources(sources)

    source_fns = {
        "qqmusic": search_qqmusic,
        "netease": search_netease,
        "kugou": lambda q, lim: search_kugou(q, limit=lim, target_duration=target_duration),
        "kuwo": search_kuwo,
        "migu": search_migu,
    }

    # 1. 多窗口 + 按指定来源并发拉取候选池（按来源分桶，兼顾搜索窗口完整展示与延迟）
    wide = limit > 6
    tasks: list[tuple[str, object, str, int]] = []
    for idx, q in enumerate(variants):
        for src_key in active_sources:
            fn = source_fns.get(src_key)
            if fn is None:
                continue
            if src_key == "netease":
                tasks.append((src_key, fn, q, (10 if wide else 5) if idx == 0 else 3))
            elif src_key == "lrclib" and idx == 0:
                tasks.append((src_key, fn, q, 10 if wide else 6))
            elif idx < 2:
                tasks.append((src_key, fn, q, (8 if wide else 5) if len(active_sources) == 1 else (6 if wide else 4)))

    by_source: dict[str, list[OnlineSongResult]] = {s: [] for s in active_sources}
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(tasks)))) as pool:
        future_map = {pool.submit(fn, q, lim): src_key for src_key, fn, q, lim in tasks}
        for fut in as_completed(future_map):
            src_key = future_map[fut]
            try:
                by_source[src_key].extend(fut.result())
            except Exception:
                continue

    # 跨来源轮询交错合并去重，并按顺序无关的 (歌名, 歌手集合) 统计跨平台重合度与各平台最高热度排名
    # 零硬编码：不依赖任何词表/歌手名/live过滤规则，纯靠“结构化顺序无关匹配 + 跨平台重合度 + 平台热度”
    dedup: dict[tuple[str, frozenset[str]], OnlineSongResult] = {}
    consensus_sources: dict[tuple[str, frozenset[str]], set[str]] = {}
    prefix_consensus_sources: dict[tuple[str, frozenset[str]], set[str]] = {}
    best_rank_map: dict[tuple[str, frozenset[str]], int] = {}
    ordered_keys: list[tuple[str, frozenset[str]]] = []
    max_bucket = max((len(v) for v in by_source.values()), default=0)
    for i in range(max_bucket):
        for src_key in active_sources:
            bucket = by_source.get(src_key) or []
            if i >= len(bucket):
                continue
            item = bucket[i]
            t_norm = _normalize(item.title)
            if not t_norm:
                continue
            art_set = frozenset(_artist_tokens(item.artist))
            key = (t_norm, art_set)
            consensus_sources.setdefault(key, set()).add(item.source)
            # 若同一首歌在不同平台带有括注/后缀（如“小幸运(...)”与“小幸运”），按纯结构前缀归并跨平台歌手重合度（无词表）
            base_struct = _normalize(re.split(r"[\(\（\[【\-—–]", item.title or "", maxsplit=1)[0])
            if base_struct and art_set:
                prefix_consensus_sources.setdefault((base_struct, art_set), set()).add(item.source)
            prev_rank = best_rank_map.get(key, 999)
            if item.source_rank < prev_rank:
                best_rank_map[key] = item.source_rank
            existing = dedup.get(key)
            if existing is None:
                dedup[key] = item
                ordered_keys.append(key)
            else:
                new_pri = (
                    item.has_lrc,
                    item.duration >= 60.0,
                    _SOURCE_AUTHORITY.get(item.source, 0.0),
                    -item.source_rank,
                    item.score,
                )
                old_pri = (
                    existing.has_lrc,
                    existing.duration >= 60.0,
                    _SOURCE_AUTHORITY.get(existing.source, 0.0),
                    -existing.source_rank,
                    existing.score,
                )
                if new_pri > old_pri:
                    if item.duration <= 0.0 and existing.duration > 0.0:
                        item.duration = existing.duration
                    if not item.album and existing.album:
                        item.album = existing.album
                    if not item.lyrics_text and existing.lyrics_text:
                        item.lyrics_text = existing.lyrics_text
                    dedup[key] = item
                else:
                    if existing.duration <= 0.0 and item.duration > 0.0:
                        existing.duration = item.duration
                    if not existing.album and item.album:
                        existing.album = item.album
                    if not existing.lyrics_text and item.lyrics_text:
                        existing.lyrics_text = item.lyrics_text

    # 优先让“精确匹配 + 跨平台高重合度 + 高热度”的候选进入并发拉词池
    def _cons_count(k: tuple[str, frozenset[str]], item: OnlineSongResult) -> int:
        c1 = len(consensus_sources.get(k, {item.source}))
        base_struct = _normalize(re.split(r"[\(\（\[【\-—–]", item.title or "", maxsplit=1)[0])
        c2 = len(prefix_consensus_sources.get((base_struct, k[1]), {item.source})) if (base_struct and k[1]) else 1
        return max(c1, c2)

    ordered_keys.sort(
        key=lambda k: (
            1 if _query_matches_title_and_artists_exact(norm_query, dedup[k].title, dedup[k].artist) else 0,
            _cons_count(k, dedup[k]),
            -best_rank_map.get(k, 99),
            1 if k[1] else 0,
        ),
        reverse=True,
    )
    candidates = [dedup[k] for k in ordered_keys][:14]
    tail_candidates = [dedup[k] for k in ordered_keys][14:max(14, limit)]
    if not candidates:
        return []

    # 2. 阶段一：并发拉取真实歌词，先只评“结构化歌名/歌手 + 第一行歌词”
    stage1: list[tuple[OnlineSongResult, float, float, list[str], str]] = []
    with ThreadPoolExecutor(max_workers=min(8, len(candidates))) as pool:
        futures = [pool.submit(_fetch_and_score_first_line, item, norm_query, language, query) for item in candidates]
        for fut in as_completed(futures):
            try:
                stage1.append(fut.result())
            except Exception:
                continue

    raw_tokens = [_normalize(tok) for tok in re.split(r"\s+", (query or "").strip()) if _normalize(tok)]

    def _all_tokens_matched(item: OnlineSongResult) -> bool:
        if len(raw_tokens) < 2:
            return False
        meta_all = _normalize(item.title) + "".join(_artist_tokens(item.artist))
        return all(tok in meta_all for tok in raw_tokens)

    has_exact_title_hit = any(
        _query_matches_title_and_artists_exact(norm_query, item.title, item.artist)
        for item, _, _, _, _ in stage1
    )
    has_all_tokens_hit = any(_all_tokens_matched(item) for item, _, _, _, _ in stage1)
    has_first_line_hit = any(first_sc >= _FIRST_LINE_MATCH_THRESHOLD for _, _, first_sc, _, _ in stage1)

    # 3. 阶段二：
    # - tier=4：精确匹配（纯歌名 或 顺序无关/穿插的歌名+完整歌手集合）；
    # - tier=3：多词查询中“全部输入词元 100% 命中 (title+artist)”的候选（缺词候选绝不能靠热度压过全词命中）；
    # - tier=2：第一行歌词命中（不混入全文）；
    # - tier=1：部分命中或全文回退匹配。
    # - 同层内纯靠“跨平台重合度 + 平台热度排名 + 元数据完整度”决定排序，零硬编码过滤。
    ranked_rows: list[tuple[int, float, int, int, OnlineSongResult]] = []
    for item, title_sc, first_sc, lines, first_preview in stage1:
        t_norm = _normalize(item.title)
        art_set = frozenset(_artist_tokens(item.artist))
        key = (t_norm, art_set)
        is_exact = _query_matches_title_and_artists_exact(norm_query, item.title, item.artist)
        is_all_tok = _all_tokens_matched(item)
        cons_cnt = _cons_count(key, item)
        best_rank = best_rank_map.get(key, item.source_rank)
        match_tier = 0
        best_line = first_preview

        if has_exact_title_hit and is_exact:
            match_tier = 4
            score = 1.0
        elif has_all_tokens_hit and is_all_tok:
            match_tier = 3
            score = title_sc
        elif has_first_line_hit:
            if first_sc >= _FIRST_LINE_MATCH_THRESHOLD:
                match_tier = 2
                score = first_sc
            elif title_sc >= 0.80:
                match_tier = 1
                score = title_sc * 0.90
            else:
                match_tier = 0
                score = max(first_sc, title_sc * 0.85)
        else:
            full_sc, full_line = _score_full_text_fallback(lines, norm_query, language, t_norm)
            if title_sc >= full_sc:
                score = title_sc
            else:
                score = full_sc
                if full_line:
                    best_line = full_line
            match_tier = 1 if score >= 0.45 else 0

        if item.has_lrc:
            score = min(1.0, score * 1.03)
        item.score = round(score, 3)
        item.preview = best_line

        # 纯信号重排分（无任何关键词硬编码）：
        # 1) 跨平台重合度：每多一个独立平台返回相同(歌名, 歌手集合)，加 +0.20（重合度是最强的自然权威信号）
        # 2) 平台原始热度排名：rank 0 (+0.14) > rank 1 (+0.105) > rank 2 (+0.07) > rank 3 (+0.035)
        # 3) 结构紧凑度（零词表）：当标题带有大量用户未输入的冗长附加字符（如冗长翻唱/DJ/串烧后缀）时自然降权；
        #    若用户显式输入了这些词（如 Live/DJ），多余字符为 0，不受降权！
        # 4) 元数据完整性：有歌手(+0.05) + 有真实LRC正文(+0.04)
        consensus_bonus = 0.20 * max(0, cons_cnt - 1)
        rank_bonus = max(0.0, 0.14 - 0.035 * min(best_rank, 4))
        extra_title_chars = max(0, len(t_norm) - len(norm_query)) if (norm_query and not is_exact) else 0
        compact_penalty = -min(0.18, 0.012 * extra_title_chars)
        dirty_dash_penalty = -0.04 if (" - " in (item.title or "")) else 0.0
        meta_bonus = (0.05 if art_set else -0.06) + (0.04 if (item.has_lrc and bool(item.lyrics_text)) else (0.01 if item.lyrics_text else -0.04))
        src_bonus = _SOURCE_AUTHORITY.get(item.source, 0.0)
        sort_score = round(
            item.score
            + consensus_bonus
            + rank_bonus
            + compact_penalty
            + dirty_dash_penalty
            + meta_bonus
            + src_bonus
            + _duration_bonus(item.duration, target_duration),
            4,
        )
        ranked_rows.append((match_tier, sort_score, cons_cnt, -best_rank, item))

    ranked_rows.sort(
        key=lambda row: (row[0], row[1], row[2], row[3], row[4].score, row[4].has_lrc),
        reverse=True,
    )
    reranked = [row[4] for row in ranked_rows]

    # 完整搜索窗口（limit > 6）返回全部按序排列的候选（杂乱长标题/低共识翻唱自然垫底）；
    # 其余调用保持精简高置信返回。
    if limit > 6:
        tail_scored: list[tuple[float, OnlineSongResult]] = []
        for item in tail_candidates:
            t_norm = _normalize(item.title)
            t_sc = _title_artist_match_score(norm_query, item.title, item.artist, language, raw_query=query)
            extra_ch = max(0, len(t_norm) - len(norm_query)) if norm_query else 0
            item.score = round(min(0.95, max(0.15, t_sc - min(0.18, 0.012 * extra_ch))), 3)
            tail_scored.append((item.score, item))
        tail_scored.sort(key=lambda r: (r[0], -r[1].source_rank), reverse=True)
        final_list = (reranked + [r[1] for r in tail_scored])[:limit]
        return [item.to_dict() for item in final_list]

    # 有高置信结果时不再用极低分垃圾结果强行凑满，避免开头或列表混入无关杂曲
    strong = [item for item in reranked if item.score >= 0.45]
    if strong:
        for item in reranked:
            if item not in strong and item.score >= 0.30:
                strong.append(item)
            if len(strong) >= limit:
                break
        final_list = strong[:limit]
    else:
        decent = [item for item in reranked if item.score >= 0.25]
        final_list = (decent or reranked)[:limit]
    return [item.to_dict() for item in final_list]
