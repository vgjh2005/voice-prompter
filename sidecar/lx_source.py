"""LX Music (洛雪音乐) 自定义音源脚本管理与执行宿主（纯 Python 标准库 + Node.js 沙箱）。

支持：
1. 导入本地 LX Music 标准 `.js` 自定义源脚本文件；
2. 通过在线 URL 导入并一键在线更新自定义源脚本；
3. 校验 `EVENT_NAMES.inited` 返回的平台（tx/wy/kg/kw/mg）与音质列表；
4. 调用已启用的自定义源获取可播放音频直链（musicUrl）与歌词（lyric）。

所有子进程严格传入 `stdin=subprocess.DEVNULL`，避免 Windows 同步匿名管道死锁。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RUNNER_SCRIPT = Path(__file__).resolve().parent / "lx_runner.mjs"
RESULT_PREFIX = "__LX_RUNNER_RESULT__"
USER_AGENT = "VoicePrompterV2/2.0 (LX-Source-Compatible)"
MAX_SCRIPT_BYTES = 5 * 1024 * 1024  # 5 MiB

# Voice Prompter 内部平台名 <-> LX Music 标准平台代号映射
PLATFORM_TO_LX = {
    "qqmusic": "tx",
    "tx": "tx",
    "netease": "wy",
    "wy": "wy",
    "kugou": "kg",
    "kg": "kg",
    "kuwo": "kw",
    "kw": "kw",
    "migu": "mg",
    "mg": "mg",
}

LX_PLATFORM_LABELS = {
    "tx": "QQ 音乐(tx)",
    "wy": "网易云音乐(wy)",
    "kg": "酷狗音乐(kg)",
    "kw": "酷我音乐(kw)",
    "mg": "咪咕音乐(mg)",
    "local": "本地(local)",
}

LX_QUALITY_LABELS = {
    "128k": "128k MP3",
    "320k": "320k MP3",
    "flac": "FLAC 无损",
    "flac24bit": "24bit Hi-Res FLAC",
    "hires": "Hi-Res 无损",
    "master": "母带级音质",
    "atmos": "杜比全景声",
    "atmos_plus": "臻品全景声",
}

LX_ACTION_LABELS = {
    "musicUrl": "音频播放/下载",
    "lyric": "歌词",
    "pic": "封面",
}

DEFAULT_TRACKED_REPO = ""

_META_TAG_RE = re.compile(r"^\s*\*?\s*@(\w+)\s+(.+?)\s*$", re.MULTILINE)
_GITHUB_REPO_RE = re.compile(
    r"^https?://github\.com/([A-Za-z0-9_.\-]+)/([A-Za-z0-9_.\-]+?)(?:\.git)?(?:/tree/([A-Za-z0-9_.\-/]+))?/?$"
)
_JS_URL_RE = re.compile(r"https?://[^\s\"'<>`)]+?\.js(?:\?[^\s\"'<>`)]*)?", re.IGNORECASE)


def format_source_capabilities(sources: dict | None) -> dict[str, str]:
    """根据 LX 音源 init 返回的 sources 结构，生成支持平台、可下载资源格式与逐平台能力简介。"""
    if not isinstance(sources, dict) or not sources:
        return {
            "platforms_summary": "未声明",
            "formats_summary": "未声明",
            "capability_lines": "未声明支持的平台与资源格式",
        }
    plat_names: list[str] = []
    all_formats: list[str] = []
    lines: list[str] = []
    for raw_key, cfg in sources.items():
        k = str(raw_key or "").strip().lower()
        if not k:
            continue
        p_label = LX_PLATFORM_LABELS.get(k, k)
        if p_label not in plat_names:
            plat_names.append(p_label)
        qualities_raw = []
        actions_raw = []
        if isinstance(cfg, dict):
            q = cfg.get("qualitys") or cfg.get("qualities") or []
            if isinstance(q, list):
                qualities_raw = [str(x).strip() for x in q if str(x).strip()]
            a = cfg.get("actions") or []
            if isinstance(a, list):
                actions_raw = [str(x).strip() for x in a if str(x).strip()]
        fmt_labels = [LX_QUALITY_LABELS.get(q.lower(), q) for q in qualities_raw]
        for f in fmt_labels:
            if f not in all_formats:
                all_formats.append(f)
        act_labels = [LX_ACTION_LABELS.get(a, a) for a in actions_raw] or ["音频播放/下载"]
        fmt_part = " / ".join(fmt_labels) if fmt_labels else "默认音质"
        act_part = "、".join(act_labels)
        lines.append(f"  - {p_label}：格式 [{fmt_part}]；能力 [{act_part}]")
    return {
        "platforms_summary": "、".join(plat_names) if plat_names else "未声明",
        "formats_summary": "、".join(all_formats) if all_formats else "默认音质",
        "capability_lines": "\n".join(lines) if lines else "未声明支持的平台与资源格式",
    }


def parse_github_repo_url(repo_url: str) -> tuple[str, str, str] | None:
    m = _GITHUB_REPO_RE.match((repo_url or "").strip())
    if not m:
        return None
    owner, repo, branch = m.group(1), m.group(2), m.group(3) or "main"
    return owner, repo, branch


def _fetch_text_quick(url: str, timeout: float = 10.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(MAX_SCRIPT_BYTES).decode("utf-8", errors="replace")


def _source_key_from_url(url: str) -> str:
    """从类似 .../sixyin/latest.js 或 .../foo.js 的链接中提取稳定的归并键（用于把原链与镜像链归为同一音源）。"""
    path = urllib.parse.urlparse(url).path.strip("/")
    parts = [p for p in path.split("/") if p]
    if not parts:
        return url
    fname = parts[-1].lower()
    if fname in {"latest.js", "index.js", "main.js"} and len(parts) >= 2:
        return f"{parts[-2].lower()}/{fname}"
    return fname


def discover_repo_sources(repo_url: str) -> list[dict]:
    """追踪 GitHub 音源仓库（或普通索引 URL），自动发现全部可用音源及其原始/镜像在线地址。"""
    repo_url = (repo_url or "").strip()
    if not repo_url:
        raise ValueError("请输入要追踪的音源仓库网址")
    gh = parse_github_repo_url(repo_url)
    grouped: dict[str, dict] = {}

    def _add_candidate(key: str, url: str, label: str = "") -> None:
        u = (url or "").strip().rstrip(".,;)")
        if not u.startswith(("http://", "https://")) or not u.lower().split("?", 1)[0].endswith(".js"):
            return
        bucket = grouped.setdefault(key, {"key": key, "label": label or key.split("/")[0], "urls": []})
        if u not in bucket["urls"]:
            bucket["urls"].append(u)

    if gh is not None:
        owner, repo, branch = gh
        readme_candidates = [
            f"https://cdn.jsdelivr.net/gh/{owner}/{repo}@{branch}/README.md",
            f"https://gh-proxy.org/raw.githubusercontent.com/{owner}/{repo}/{branch}/README.md",
            f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/README.md",
        ]
        readme_text = ""
        for r_url in readme_candidates:
            try:
                txt = _fetch_text_quick(r_url, timeout=8.0)
                if txt and ("http" in txt or ".js" in txt):
                    readme_text = txt
                    break
            except Exception:
                continue
        if readme_text:
            for u in _JS_URL_RE.findall(readme_text):
                # 忽略仓库外无关脚本，或仅收集包含仓库名/常见音源脚本的 .js 链接
                k = _source_key_from_url(u)
                _add_candidate(k, u)

        # 同时补充 jsDelivr 文件树（免 GitHub API 403 限流），把子目录下的 latest.js 也全部收录
        try:
            tree_raw = _fetch_text_quick(f"https://data.jsdelivr.com/v1/package/gh/{owner}/{repo}@{branch}/flat", timeout=8.0)
            tree = json.loads(tree_raw)
            files = [str(f.get("name") or "").lstrip("/") for f in (tree.get("files") or []) if isinstance(f, dict)]
            # 优先收录 */latest.js；若某子目录没有 latest.js，再收录其 .js
            dirs_with_latest = {p.rsplit("/", 1)[0] for p in files if p.lower().endswith("/latest.js") and "/" in p}
            for rel in files:
                low = rel.lower()
                if not low.endswith(".js"):
                    continue
                if "/" in rel:
                    parent = rel.rsplit("/", 1)[0]
                    if parent in dirs_with_latest and not low.endswith("/latest.js"):
                        continue
                k = _source_key_from_url(f"https://example.com/{rel}")
                _add_candidate(k, f"https://cdn.jsdelivr.net/gh/{owner}/{repo}@{branch}/{rel}")
                _add_candidate(k, f"https://gh-proxy.org/raw.githubusercontent.com/{owner}/{repo}/{branch}/{rel}")
                _add_candidate(k, f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{rel}")
        except Exception:
            pass
    else:
        # 通用网页 / Markdown / 离线本地测试服务器索引页
        idx_url = repo_url if repo_url.endswith((".md", ".txt", ".html", ".json")) else (repo_url.rstrip("/") + "/README.md")
        txt = _fetch_text_quick(idx_url, timeout=8.0)
        for u in _JS_URL_RE.findall(txt):
            _add_candidate(_source_key_from_url(u), u)

    # 调整每个音源的候选 URL 顺序：优先国内可直连的加速/CDN地址（jsdelivr / gh-proxy），再回退 raw.githubusercontent.com
    def _url_priority(u: str) -> tuple[int, str]:
        lu = u.lower()
        if "127.0.0.1" in lu or "localhost" in lu:
            return (0, u)
        if "cdn.jsdelivr.net" in lu:
            return (1, u)
        if "gh-proxy" in lu or "ghproxy" in lu:
            return (2, u)
        if "raw.githubusercontent.com" in lu:
            return (3, u)
        return (2, u)

    out = []
    for key in sorted(grouped.keys()):
        item = grouped[key]
        item["urls"] = sorted(item["urls"], key=_url_priority)
        out.append(item)
    return out


def default_lx_sources_dir() -> Path:
    root = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "VoicePrompterV2" / "lx_sources"
    return root


def find_node_executable() -> str | None:
    """查找可用的 Node.js 可执行文件（用于运行标准 LX Music JS 自定义源）。"""
    env_node = os.environ.get("VOICE_PROMPTER_NODE", "").strip()
    if env_node and Path(env_node).is_file():
        return env_node
    found = shutil.which("node")
    if found:
        return found
    candidates = (
        Path(r"C:\Program Files\nodejs\node.exe"),
        Path(r"C:\Program Files (x86)\nodejs\node.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "nodejs" / "node.exe",
    )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def parse_script_metadata(script_text: str) -> dict[str, str]:
    """解析 LX Music 自定义源脚本头部的 @name / @description / @version / @author / @homepage。"""
    head = (script_text or "")[:4096]
    block_match = re.search(r"/\*\*?([\s\S]*?)\*/", head)
    region = block_match.group(1) if block_match else head
    meta = {
        "name": "",
        "description": "",
        "version": "",
        "author": "",
        "homepage": "",
        "update_url": "",
    }
    for key, val in _META_TAG_RE.findall(region):
        lk = key.lower()
        v = val.strip()
        if lk == "name" and not meta["name"]:
            meta["name"] = v
        elif lk in {"description", "desc"} and not meta["description"]:
            meta["description"] = v
        elif lk == "version" and not meta["version"]:
            meta["version"] = v
        elif lk == "author" and not meta["author"]:
            meta["author"] = v
        elif lk == "homepage" and not meta["homepage"]:
            meta["homepage"] = v
        elif lk in {"updateurl", "update_url", "downloadurl"} and not meta["update_url"]:
            meta["update_url"] = v
    return meta


def _download_script_text(url: str, timeout: float = 15.0) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("仅支持 http:// 或 https:// 网址导入音源脚本")
    req = urllib.request.Request(
        url.strip(),
        headers={"User-Agent": USER_AGENT, "Accept": "text/javascript, application/javascript, text/plain, */*"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = resp.read(MAX_SCRIPT_BYTES + 1)
    if len(data) > MAX_SCRIPT_BYTES:
        raise ValueError("音源脚本体积超过 5MB 上限")
    text = data.decode("utf-8", errors="replace")
    stripped = text.lstrip().lower()
    if stripped.startswith("<!doctype html") or stripped.startswith("<html"):
        raise ValueError("目标网址返回了 HTML 网页而不是 .js 音源脚本文件")
    if len(text.strip()) < 20:
        raise ValueError("下载到的音源脚本内容为空或过短")
    return text


def _run_lx_script(
    script_path: Path,
    script_info: dict,
    mode: str,
    source: str = "",
    music_info: dict | None = None,
    qualities: list[str] | None = None,
    timeout: float = 18.0,
) -> dict:
    node = find_node_executable()
    if not node:
        return {
            "ok": False,
            "error": "未检测到 Node.js（运行 LX Music 自定义 JS 音源需要 Node.js，请先安装 Node.js 或设置 VOICE_PROMPTER_NODE）",
        }
    if not RUNNER_SCRIPT.is_file():
        return {"ok": False, "error": f"缺少 LX 音源运行器：{RUNNER_SCRIPT}"}
    if not script_path.is_file():
        return {"ok": False, "error": f"音源脚本文件不存在：{script_path}"}

    payload = {
        "scriptPath": str(script_path),
        "scriptInfo": {
            "name": str(script_info.get("name") or ""),
            "description": str(script_info.get("description") or ""),
            "version": str(script_info.get("version") or ""),
            "author": str(script_info.get("author") or ""),
            "homepage": str(script_info.get("homepage") or ""),
        },
        "mode": mode,
        "source": source,
        "musicInfo": music_info or {},
        "qualities": qualities or ["320k", "128k", "flac"],
        "initTimeoutMs": 8000,
    }
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump(payload, tf, ensure_ascii=False)
            tmp_path = Path(tf.name)
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        proc = subprocess.run(
            [node, str(RUNNER_SCRIPT), str(tmp_path)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            creationflags=creationflags,
        )
        stdout = proc.stdout or ""
        for line in reversed(stdout.splitlines()):
            if line.startswith(RESULT_PREFIX):
                raw_json = line[len(RESULT_PREFIX):].strip()
                return json.loads(raw_json)
        err_out = (proc.stderr or stdout).strip()[:300]
        return {"ok": False, "error": f"LX 音源执行未返回结构化结果：{err_out or f'exit={proc.returncode}'}"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "LX 音源脚本执行超时"}
    except Exception as exc:
        return {"ok": False, "error": f"LX 音源执行异常：{exc}"}
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass


def _parse_total_bytes(headers) -> int:
    cr = str(headers.get("Content-Range") or "").strip()
    if "/" in cr:
        tail = cr.rsplit("/", 1)[1].strip()
        if tail.isdigit():
            return int(tail)
    cl = str(headers.get("Content-Length") or "").strip()
    if cl.isdigit():
        return int(cl)
    return 0


def probe_playable_audio_url(url: str, timeout: float = 5.5, expected_duration: float = 0.0) -> tuple[bool, str, str, int, bool]:
    """实测音频 URL 是否真正可下载且非 30~60 秒试听片段。

    返回: (ok, content_type, reason, total_bytes, is_trial)
    """
    if not url or not url.startswith(("http://", "https://")):
        return False, "", "无效链接", 0, False
    try:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Range": "bytes=0-1023",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200) or 200
            ct = str(resp.headers.get("Content-Type") or "").lower()
            total_bytes = _parse_total_bytes(resp.headers)
            chunk = resp.read(256)
            if status in (200, 206) and "text/html" not in ct and "application/json" not in ct and len(chunk) >= 32:
                is_trial = False
                if expected_duration >= 60.0 and total_bytes > 0:
                    # 纯比特率下界估算：完整曲目按最低 ~76kbps 推算也应 >= duration * 9500 字节；30~60s 试听远低于该下界
                    min_full_bytes = max(900_000, int(expected_duration * 9500))
                    if total_bytes < min_full_bytes:
                        is_trial = True
                return True, ct, f"HTTP {status}", total_bytes, is_trial
            return False, ct, f"HTTP {status} ({ct or 'empty'})", total_bytes, False
    except urllib.error.HTTPError as exc:
        return False, "", f"HTTP {exc.code}", 0, False
    except Exception as exc:
        return False, "", str(exc)[:80], 0, False


class _LxNodeDaemon:
    """常驻 Node.js LX 音源执行守护进程：缓存各脚本已初始化的 VM 沙箱，省去每次冷启动 Node 与重跑 init 的 350~600ms 延迟。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._proc: subprocess.Popen | None = None
        self._ready = threading.Event()
        self._next_id = 0
        self._pending: dict[int, tuple[threading.Event, dict]] = {}
        self._closed = False

    def _ensure_running(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            if self._proc is not None and self._proc.poll() is None and self._ready.is_set():
                return True
            if self._proc is not None and self._proc.poll() is None:
                pass
            else:
                node = find_node_executable()
                if not node or not RUNNER_SCRIPT.is_file():
                    return False
                self._ready.clear()
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                try:
                    self._proc = subprocess.Popen(
                        [node, str(RUNNER_SCRIPT), "--daemon"],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                        creationflags=creationflags,
                    )
                except OSError:
                    self._proc = None
                    return False
                threading.Thread(
                    target=self._read_loop, args=(self._proc,), name="LxNodeDaemonReader", daemon=True
                ).start()
        return self._ready.wait(timeout=4.0)

    def _read_loop(self, proc: subprocess.Popen) -> None:
        try:
            if proc.stdout is None:
                return
            for raw in iter(proc.stdout.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith(RESULT_PREFIX):
                    continue
                try:
                    msg = json.loads(line[len(RESULT_PREFIX):].strip())
                except Exception:
                    continue
                if msg.get("type") == "ready":
                    self._ready.set()
                    continue
                req_id = msg.get("id")
                with self._lock:
                    slot = self._pending.pop(req_id, None)
                if slot is not None:
                    ev, box = slot
                    box["res"] = msg
                    ev.set()
        finally:
            with self._lock:
                for _rid, (ev, box) in list(self._pending.items()):
                    box.setdefault("res", {"ok": False, "error": "LX 守护进程已退出"})
                    ev.set()
                self._pending.clear()
                if self._proc is proc:
                    self._proc = None
                self._ready.clear()

    def request(self, payload: dict, timeout: float = 8.0) -> dict | None:
        if not self._ensure_running():
            return None
        ev = threading.Event()
        box: dict = {}
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return None
            self._next_id += 1
            req_id = self._next_id
            req = dict(payload)
            req["id"] = req_id
            self._pending[req_id] = (ev, box)
            try:
                raw = (json.dumps(req, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                proc.stdin.write(raw)
                proc.stdin.flush()
            except OSError:
                self._pending.pop(req_id, None)
                return None
        if not ev.wait(timeout=timeout):
            with self._lock:
                self._pending.pop(req_id, None)
            return {"ok": False, "error": "LX 音源解析超时"}
        return box.get("res")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            proc, self._proc = self._proc, None
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(b'{"type":"shutdown"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass


class LxSourceManager:
    """管理本地导入与在线更新的 LX Music 自定义源脚本。"""

    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory) if directory else default_lx_sources_dir()
        self.manifest_path = self.directory / "manifest.json"
        # 运行期 + 持久化健康度权重：活源置顶实现点击即秒播，报错/522/超时源大幅降权沉底
        self._health_rank: dict[str, int] = {}
        self._health_lock = threading.Lock()
        self._daemon = _LxNodeDaemon()
        self._url_cache: dict[tuple[str, str], tuple[float, dict]] = {}
        self._cache_lock = threading.Lock()
        self._load_persisted_health()

    def close(self) -> None:
        self._daemon.close()

    def _run_entry(
        self,
        entry: dict,
        mode: str,
        source: str = "",
        music_info: dict | None = None,
        qualities: list[str] | None = None,
        timeout: float = 8.0,
    ) -> dict:
        script_path = Path(str(entry.get("script_path") or ""))
        if not script_path.is_file():
            return {"ok": False, "error": f"音源脚本文件不存在：{script_path}"}
        payload = {
            "scriptPath": str(script_path),
            "scriptInfo": {
                "name": str(entry.get("name") or ""),
                "description": str(entry.get("description") or ""),
                "version": str(entry.get("version") or ""),
                "author": str(entry.get("author") or ""),
                "homepage": str(entry.get("homepage") or ""),
            },
            "mode": mode,
            "source": source,
            "musicInfo": music_info or {},
            "qualities": qualities or ["320k", "128k", "flac"],
            "initTimeoutMs": 6000,
            "timeoutMs": int(max(3000, (timeout - 1.0) * 1000)),
        }
        res = self._daemon.request(payload, timeout=timeout)
        if res is not None:
            return res
        return _run_lx_script(
            script_path,
            entry,
            mode=mode,
            source=source,
            music_info=music_info,
            qualities=qualities,
            timeout=timeout,
        )

    def _load_persisted_health(self) -> None:
        data = self._load_manifest()
        for entry in data.get("sources", []):
            if isinstance(entry, dict) and entry.get("id"):
                self._health_rank[str(entry["id"])] = int(entry.get("health_score", 0) or 0)

    def _adjust_health(self, source_id: str, delta: int, last_error: str | None = None) -> None:
        if not source_id:
            return
        with self._health_lock:
            cur = self._health_rank.get(source_id, 0)
            new_val = max(-30, min(30, cur + delta))
            self._health_rank[source_id] = new_val
            try:
                manifest = self._load_manifest()
                changed = False
                for entry in manifest.get("sources", []):
                    if entry.get("id") == source_id:
                        entry["health_score"] = new_val
                        if last_error is not None:
                            entry["last_error"] = last_error
                        changed = True
                        break
                if changed:
                    self._save_manifest(manifest)
            except Exception:
                pass

    def _ensure_dir(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)

    def _load_manifest(self) -> dict:
        if not self.manifest_path.is_file():
            return {"sources": []}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("sources"), list):
                return data
        except Exception:
            pass
        return {"sources": []}

    def _save_manifest(self, data: dict) -> None:
        self._ensure_dir()
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.manifest_path)

    def list_sources(self) -> list[dict]:
        data = self._load_manifest()
        out = []
        for entry in data.get("sources", []):
            if not isinstance(entry, dict):
                continue
            item = dict(entry)
            script_file = self.directory / str(item.get("filename") or "")
            item["exists"] = script_file.is_file()
            item["script_path"] = str(script_file)
            caps = format_source_capabilities(item.get("sources"))
            item.setdefault("platforms_summary", caps["platforms_summary"])
            item.setdefault("formats_summary", caps["formats_summary"])
            item.setdefault("capability_lines", caps["capability_lines"])
            item.setdefault("mirror_urls", [item["update_url"]] if item.get("update_url") else [])
            out.append(item)
        return out

    def get_tracked_repos(self) -> list[str]:
        data = self._load_manifest()
        repos = data.get("tracked_repos")
        if isinstance(repos, list) and repos:
            return [str(r).strip() for r in repos if str(r).strip()]
        return [DEFAULT_TRACKED_REPO] if DEFAULT_TRACKED_REPO else []

    def _upsert_script(
        self,
        script_text: str,
        fallback_name: str,
        update_url: str = "",
        existing_id: str = "",
        origin: str = "file",
        mirror_urls: list[str] | None = None,
        repo_url: str = "",
        repo_key: str = "",
    ) -> dict:
        self._ensure_dir()
        meta = parse_script_metadata(script_text)
        name = meta["name"] or fallback_name or "未命名 LX 音源"
        eff_update_url = (update_url or meta["update_url"] or "").strip()
        src_id = existing_id or hashlib.sha1(f"{repo_key or name}:{eff_update_url or time.time_ns()}".encode("utf-8")).hexdigest()[:12]
        filename = f"lx_{src_id}.js"
        script_path = self.directory / filename
        tmp = script_path.with_suffix(".js.tmp")
        tmp.write_text(script_text, encoding="utf-8")
        os.replace(tmp, script_path)

        # 运行 init 校验脚本是否符合 LX Music 规范
        probe = _run_lx_script(script_path, {**meta, "name": name}, mode="init")
        supported_sources = probe.get("sources") if isinstance(probe.get("sources"), dict) else {}
        update_alert = probe.get("updateAlert") if isinstance(probe.get("updateAlert"), dict) else None
        if not eff_update_url and update_alert and isinstance(update_alert.get("updateUrl"), str):
            u = update_alert["updateUrl"].strip()
            if u.startswith(("http://", "https://")) and u.lower().endswith(".js"):
                eff_update_url = u

        all_mirrors: list[str] = []
        for u in ([eff_update_url] + list(mirror_urls or [])):
            u = str(u or "").strip()
            if u and u not in all_mirrors:
                all_mirrors.append(u)

        caps = format_source_capabilities(supported_sources)
        manifest = self._load_manifest()
        entries: list[dict] = manifest.get("sources", [])
        has_enabled = any(bool(e.get("enabled")) for e in entries if e.get("id") != src_id)

        record = {
            "id": src_id,
            "name": name,
            "description": meta["description"],
            "version": meta["version"] or "未知",
            "author": meta["author"],
            "homepage": meta["homepage"],
            "update_url": eff_update_url,
            "mirror_urls": all_mirrors,
            "repo_url": repo_url.strip(),
            "repo_key": repo_key.strip(),
            "origin": origin,
            "filename": filename,
            "sha256": hashlib.sha256(script_text.encode("utf-8")).hexdigest(),
            "enabled": True if (probe.get("ok") and not has_enabled) else bool(probe.get("ok")),
            "init_ok": bool(probe.get("ok")),
            "last_error": "" if probe.get("ok") else str(probe.get("error") or "初始化失败"),
            "sources": supported_sources,
            "platforms_summary": caps["platforms_summary"],
            "formats_summary": caps["formats_summary"],
            "capability_lines": caps["capability_lines"],
            "update_alert": update_alert,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        replaced = False
        for idx, e in enumerate(entries):
            if e.get("id") == src_id:
                record["enabled"] = bool(e.get("enabled", True)) if probe.get("ok") else False
                entries[idx] = record
                replaced = True
                break
        if not replaced:
            entries.append(record)
        manifest["sources"] = entries
        self._save_manifest(manifest)
        record["script_path"] = str(script_path)
        record["exists"] = True
        return record

    def import_file(self, file_path: str, update_url: str = "") -> dict:
        p = Path(file_path)
        if not p.is_file():
            raise FileNotFoundError(f"找不到音源文件：{file_path}")
        if p.stat().st_size > MAX_SCRIPT_BYTES:
            raise ValueError("音源脚本文件超过 5MB 限制")
        text = p.read_text(encoding="utf-8", errors="replace")
        return self._upsert_script(text, fallback_name=p.stem, update_url=update_url, origin="file")

    def import_url(self, url: str) -> dict:
        text = _download_script_text(url)
        tail = Path(urllib.parse.urlparse(url).path).stem or "在线音源"
        # 如果已存在相同 update_url 的源，直接覆盖更新而不是重复新增
        existing_id = ""
        for entry in self._load_manifest().get("sources", []):
            if str(entry.get("update_url") or "").strip() == url.strip():
                existing_id = str(entry.get("id") or "")
                break
        return self._upsert_script(text, fallback_name=tail, update_url=url.strip(), existing_id=existing_id, origin="url")

    def update_source(self, source_id: str) -> dict:
        manifest = self._load_manifest()
        target = next((e for e in manifest.get("sources", []) if e.get("id") == source_id), None)
        if target is None:
            raise ValueError("未找到指定的自定义音源")
        candidates: list[str] = []
        for u in ([target.get("update_url")] + list(target.get("mirror_urls") or [])):
            u = str(u or "").strip()
            if u and u not in candidates:
                candidates.append(u)
        alert = target.get("update_alert") or {}
        cand = str(alert.get("updateUrl") or "").strip()
        if cand.startswith(("http://", "https://")) and cand.lower().endswith(".js") and cand not in candidates:
            candidates.append(cand)
        if not candidates:
            raise ValueError("该音源未配置在线更新网址（updateUrl），请先通过网址导入或追踪仓库同步")
        old_sha = str(target.get("sha256") or "")
        old_ver = str(target.get("version") or "")
        text = ""
        used_url = ""
        last_err = None
        for u in candidates:
            try:
                text = _download_script_text(u, timeout=12.0)
                used_url = u
                break
            except Exception as exc:
                last_err = exc
        if not text:
            raise RuntimeError(f"所有在线更新地址均无法拉取：{last_err}")
        updated = self._upsert_script(
            text,
            fallback_name=str(target.get("name") or "在线音源"),
            update_url=used_url,
            existing_id=source_id,
            origin="url",
            mirror_urls=candidates,
            repo_url=str(target.get("repo_url") or ""),
            repo_key=str(target.get("repo_key") or ""),
        )
        updated["changed"] = (updated.get("sha256") != old_sha) or (updated.get("version") != old_ver)
        return updated

    def sync_repo(self, repo_url: str, on_progress=None) -> dict:
        """追踪指定 GitHub 音源仓库：自动发现所有音源、拉取可用在线地址、校验并发现更新。"""
        repo_url = (repo_url or DEFAULT_TRACKED_REPO).strip()
        if not repo_url:
            return {
                "ok": False,
                "repo_url": "",
                "discovered": 0,
                "added": 0,
                "updated": 0,
                "failed": 0,
                "message": "请先输入要追踪的 GitHub 音源仓库网址",
                "sources": self.list_sources(),
            }
        manifest = self._load_manifest()
        tracked = [str(r).strip() for r in (manifest.get("tracked_repos") or []) if str(r).strip()]
        if repo_url not in tracked:
            tracked.insert(0, repo_url)
        else:
            tracked.remove(repo_url)
            tracked.insert(0, repo_url)
        manifest["tracked_repos"] = tracked[:10]
        self._save_manifest(manifest)

        if on_progress:
            on_progress(f"正在扫描仓库索引：{repo_url}…")
        discovered = discover_repo_sources(repo_url)
        if not discovered:
            return {
                "ok": False,
                "repo_url": repo_url,
                "discovered": 0,
                "added": 0,
                "updated": 0,
                "unchanged": 0,
                "working": 0,
                "failed": 0,
                "message": f"未能从 {repo_url} 发现任何 .js 音源脚本，请检查网络或仓库地址",
                "sources": self.list_sources(),
            }

        added = 0
        updated = 0
        unchanged = 0
        working = 0
        failed = 0
        total = len(discovered)

        for idx, item in enumerate(discovered, 1):
            r_key = str(item.get("key") or "")
            label = str(item.get("label") or r_key)
            urls = list(item.get("urls") or [])
            if on_progress:
                on_progress(f"正在检测并校验音源 ({idx}/{total})：{label}…")

            # 查找本地是否已有同源记录
            existing = None
            for e in self._load_manifest().get("sources", []):
                if e.get("repo_key") and e.get("repo_key") == r_key:
                    existing = e
                    break
                e_urls = set([str(e.get("update_url") or "")] + [str(x) for x in (e.get("mirror_urls") or [])])
                if any(u in e_urls for u in urls):
                    existing = e
                    break

            script_text = ""
            working_url = ""
            for u in urls:
                try:
                    script_text = _download_script_text(u, timeout=10.0)
                    working_url = u
                    break
                except Exception:
                    continue
            if not script_text:
                failed += 1
                continue

            new_sha = hashlib.sha256(script_text.encode("utf-8")).hexdigest()
            old_sha = str(existing.get("sha256") or "") if existing else ""
            old_ver = str(existing.get("version") or "") if existing else ""

            if existing and new_sha == old_sha and existing.get("init_ok"):
                # 内容未变化，但更新可复用在线地址与镜像列表
                manifest = self._load_manifest()
                for e in manifest.get("sources", []):
                    if e.get("id") == existing.get("id"):
                        e["update_url"] = working_url
                        e["mirror_urls"] = [working_url] + [u for u in urls if u != working_url]
                        e["repo_url"] = repo_url
                        e["repo_key"] = r_key
                        caps = format_source_capabilities(e.get("sources"))
                        e["platforms_summary"] = caps["platforms_summary"]
                        e["formats_summary"] = caps["formats_summary"]
                        e["capability_lines"] = caps["capability_lines"]
                        break
                self._save_manifest(manifest)
                unchanged += 1
                working += 1
                continue

            rec = self._upsert_script(
                script_text,
                fallback_name=label,
                update_url=working_url,
                existing_id=str(existing.get("id") or "") if existing else "",
                origin="repo",
                mirror_urls=urls,
                repo_url=repo_url,
                repo_key=r_key,
            )
            if rec.get("init_ok"):
                working += 1
                if not existing:
                    added += 1
                elif rec.get("sha256") != old_sha or rec.get("version") != old_ver:
                    updated += 1
                else:
                    unchanged += 1
            else:
                failed += 1

        msg = (
            f"仓库同步完成：共发现 {total} 个音源，可用 {working} 个"
            f"（新增 {added}，更新 {updated}，已是最新 {unchanged}，不可用/失败 {failed}）"
        )
        return {
            "ok": True,
            "repo_url": repo_url,
            "discovered": total,
            "added": added,
            "updated": updated,
            "unchanged": unchanged,
            "working": working,
            "failed": failed,
            "message": msg,
            "sources": self.list_sources(),
        }

    def update_all(self, on_progress=None) -> dict:
        """一键检查并在线更新所有已配置在线地址的音源。"""
        entries = self.list_sources()
        updatable = [e for e in entries if e.get("update_url") or e.get("mirror_urls")]
        updated = 0
        unchanged = 0
        failed = 0
        total = len(updatable)
        for idx, e in enumerate(updatable, 1):
            if on_progress:
                on_progress(f"正在检查更新 ({idx}/{total})：{e.get('name', '')}…")
            try:
                res = self.update_source(str(e["id"]))
                if res.get("init_ok"):
                    if res.get("changed"):
                        updated += 1
                    else:
                        unchanged += 1
                else:
                    failed += 1
            except Exception:
                failed += 1
        msg = f"全部音源更新检查完成：共检查 {total} 个，已更新 {updated} 个，已是最新 {unchanged} 个，失败 {failed} 个"
        return {
            "ok": True,
            "total": total,
            "updated": updated,
            "unchanged": unchanged,
            "failed": failed,
            "message": msg,
            "sources": self.list_sources(),
        }

    def set_enabled(self, source_id: str, enabled: bool) -> list[dict]:
        manifest = self._load_manifest()
        for entry in manifest.get("sources", []):
            if entry.get("id") == source_id:
                entry["enabled"] = bool(enabled)
        self._save_manifest(manifest)
        return self.list_sources()

    def remove_source(self, source_id: str) -> list[dict]:
        manifest = self._load_manifest()
        kept = []
        for entry in manifest.get("sources", []):
            if entry.get("id") == source_id:
                script_file = self.directory / str(entry.get("filename") or "")
                try:
                    script_file.unlink(missing_ok=True)
                except Exception:
                    pass
                continue
            kept.append(entry)
        manifest["sources"] = kept
        self._save_manifest(manifest)
        return self.list_sources()

    def test_source(self, source_id: str) -> dict:
        manifest = self._load_manifest()
        for entry in manifest.get("sources", []):
            if entry.get("id") == source_id:
                script_file = self.directory / str(entry.get("filename") or "")
                res = _run_lx_script(script_file, entry, mode="init")
                entry["init_ok"] = bool(res.get("ok"))
                entry["last_error"] = "" if res.get("ok") else str(res.get("error") or "初始化失败")
                if isinstance(res.get("sources"), dict) and res.get("sources"):
                    entry["sources"] = res["sources"]
                    caps = format_source_capabilities(res["sources"])
                    entry["platforms_summary"] = caps["platforms_summary"]
                    entry["formats_summary"] = caps["formats_summary"]
                    entry["capability_lines"] = caps["capability_lines"]
                if isinstance(res.get("updateAlert"), dict):
                    entry["update_alert"] = res["updateAlert"]
                self._save_manifest(manifest)
                return {"ok": bool(res.get("ok")), "entry": entry, "error": entry["last_error"]}
        return {"ok": False, "error": "未找到指定的自定义音源"}

    def _candidate_entries(self, lx_platform: str, source_id: str = "") -> list[dict]:
        entries = self.list_sources()
        if source_id:
            return [e for e in entries if e.get("id") == source_id and e.get("exists")]
        matched = []
        for idx, e in enumerate(entries):
            if not e.get("enabled") or not e.get("exists"):
                continue
            srcs = e.get("sources") or {}
            if not srcs or lx_platform in srcs:
                matched.append((self._health_rank.get(str(e.get("id") or ""), 0), -idx, e))
        matched.sort(key=lambda row: (row[0], row[1]), reverse=True)
        return [row[2] for row in matched]

    def invalidate_url_cache(self, platform: str, song_id: str) -> None:
        lx_plat = PLATFORM_TO_LX.get(str(platform or "").strip().lower(), str(platform or "").strip().lower())
        with self._cache_lock:
            self._url_cache.pop((lx_plat, str(song_id or "")), None)

    def penalize_source(self, source_id: str, delta: int = -10, reason: str = "") -> None:
        """对返回错版/串歌手/时长严重不匹配音频的音源降权，避免后续竞速继续胜出。"""
        if source_id:
            self._adjust_health(source_id, int(delta), last_error=reason or "音频时长不匹配")

    def resolve_music_url(
        self,
        platform: str,
        music_info: dict,
        source_id: str = "",
        qualities: list[str] | None = None,
        verify_playable: bool = True,
        expected_duration: float = 0.0,
        exclude_source_ids: set[str] | None = None,
    ) -> dict:
        lx_plat = PLATFORM_TO_LX.get(str(platform or "").strip().lower(), "")
        if not lx_plat:
            return {"ok": False, "error": f"平台 {platform} 暂不支持 LX 自定义源映射"}
        entries = self._candidate_entries(lx_plat, source_id=source_id)
        if exclude_source_ids:
            entries = [e for e in entries if str(e.get("id") or "") not in exclude_source_ids]
        if not entries:
            return {"ok": False, "error": f"没有已启用且支持 {LX_PLATFORM_LABELS.get(lx_plat, lx_plat)} 的 LX 自定义音源"}

        # 若未显式传入 expected_duration，尝试从 music_info.interval ("mm:ss") 解析
        exp_dur = float(expected_duration or 0.0)
        if exp_dur <= 0.0 and isinstance(music_info, dict):
            iv = str(music_info.get("interval") or "")
            if ":" in iv:
                try:
                    mm, ss = iv.split(":", 1)
                    exp_dur = int(mm) * 60 + float(ss)
                except Exception:
                    exp_dur = 0.0

        song_key = str((music_info or {}).get("songmid") or (music_info or {}).get("id") or (music_info or {}).get("hash") or "")
        if not source_id and not exclude_source_ids and song_key:
            with self._cache_lock:
                hit = self._url_cache.get((lx_plat, song_key))
                if hit and hit[0] > time.monotonic():
                    return dict(hit[1])

        req_qualities = qualities or ["320k", "128k", "flac"]

        def _try_one(entry: dict) -> tuple[bool, dict, str]:
            eid = str(entry.get("id") or "")
            res = self._run_entry(
                entry,
                mode="musicUrl",
                source=lx_plat,
                music_info=music_info,
                qualities=req_qualities,
                timeout=6.5,
            )
            if not (res.get("ok") and res.get("url")):
                err = str(res.get("error") or "音源未返回播放地址")
                self._adjust_health(eid, -4, last_error=err)
                return False, {}, err
            url = str(res["url"])
            if not verify_playable:
                self._adjust_health(eid, +4, last_error="")
                return True, {
                    "ok": True,
                    "url": url,
                    "quality": str(res.get("quality") or ""),
                    "source_name": str(entry.get("name") or ""),
                    "source_id": eid,
                    "platform": lx_plat,
                    "content_type": "",
                    "total_bytes": 0,
                    "is_trial": False,
                }, ""
            ok_url, ct, reason, total_bytes, is_trial = probe_playable_audio_url(
                url, timeout=3.5, expected_duration=exp_dur
            )
            if not ok_url:
                self._adjust_health(eid, -6, last_error=f"链接不可用（{reason}）")
                return False, {}, f"{entry.get('name', '')} 返回的链接不可用（{reason}）"
            if is_trial:
                # 严格拦截 30~60 秒试听片段，绝不串播试听！
                self._adjust_health(eid, -2, last_error=f"拦截试听片段（{total_bytes // 1024}KB）")
                return False, {}, f"{entry.get('name', '')} 仅返回试听片段（{total_bytes // 1024}KB），已拦截"
            self._adjust_health(eid, +5, last_error="")
            return True, {
                "ok": True,
                "url": url,
                "quality": str(res.get("quality") or ""),
                "source_name": str(entry.get("name") or ""),
                "source_id": eid,
                "platform": lx_plat,
                "content_type": ct,
                "total_bytes": total_bytes,
                "is_trial": False,
            }, ""

        # 分批并行竞速（每批并发 4 个最高健康度源）：最快返回完整可播直链的源立即胜出，极大压缩等待延迟！
        last_err = ""
        batch_size = 1 if source_id else 4
        for start in range(0, len(entries), batch_size):
            batch = entries[start: start + batch_size]
            if len(batch) == 1:
                ok_one, payload, err_one = _try_one(batch[0])
                if ok_one:
                    if song_key and not source_id:
                        with self._cache_lock:
                            self._url_cache[(lx_plat, song_key)] = (time.monotonic() + 600.0, dict(payload))
                    return payload
                last_err = err_one or last_err
                continue

            pool = ThreadPoolExecutor(max_workers=len(batch))
            try:
                futs = [pool.submit(_try_one, e) for e in batch]
                for fut in as_completed(futs):
                    try:
                        ok_one, payload, err_one = fut.result()
                    except Exception as exc:
                        last_err = str(exc)
                        continue
                    if ok_one:
                        if song_key and not source_id:
                            with self._cache_lock:
                                self._url_cache[(lx_plat, song_key)] = (time.monotonic() + 600.0, dict(payload))
                        pool.shutdown(wait=False, cancel_futures=True)
                        return payload
                    if err_one:
                        last_err = err_one
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

        return {"ok": False, "error": last_err or "所有已启用的 LX 音源均未能解析到完整可播放链接"}

    def resolve_lyric(self, platform: str, music_info: dict, source_id: str = "") -> dict:
        lx_plat = PLATFORM_TO_LX.get(str(platform or "").strip().lower(), "")
        if not lx_plat:
            return {"ok": False, "error": f"平台 {platform} 暂不支持 LX 自定义源映射"}
        entries = self._candidate_entries(lx_plat, source_id=source_id)
        if not entries:
            return {"ok": False, "error": "没有已启用的 LX 自定义音源"}
        last_err = ""
        for entry in entries:
            srcs = entry.get("sources") or {}
            src_cfg = srcs.get(lx_plat) or {}
            actions = src_cfg.get("actions")
            if isinstance(actions, list) and "lyric" not in actions:
                continue
            res = self._run_entry(
                entry,
                mode="lyric",
                source=lx_plat,
                music_info=music_info,
                timeout=7.0,
            )
            if res.get("ok") and res.get("lyric"):
                return {
                    "ok": True,
                    "lyric": str(res["lyric"]),
                    "tlyric": str(res.get("tlyric") or ""),
                    "source_name": str(entry.get("name") or ""),
                }
            last_err = str(res.get("error") or "")
        return {"ok": False, "error": last_err or "LX 音源未提供该曲目歌词"}
