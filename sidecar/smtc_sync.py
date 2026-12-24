"""多源伴奏媒体播放进度实时同步器（Windows SMTC + MPC-HC / MPC-BE 原生零配置追踪）。

同时支持两大播放源（零第三方 Python 包）：
1. MPC-HC / MPC-BE 原生追踪（纯 Win32 API，无需开启 SMTC 或 Web 接口即可开箱即用）：
   - 若用户开启了 MPC-HC Web 接口（127.0.0.1:port/variables.html），直接获取毫秒级精确位置；
   - 否则直接读取 `MediaPlayerClassicW` 状态栏时间与播放状态控件，并在秒跳边界自动做亚秒插值，
     精度可达 ~0.1 秒，最小化/后台播放同样稳定追踪；
2. Windows SMTC（系统媒体传输控制）：
   - 自动跟踪网易云音乐、QQ 音乐、酷狗、Foobar2000、VLC、Edge/Chrome 网页伴奏等。
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import html
import json
import os
import re
import subprocess
import threading
import time
import urllib.request
from typing import Callable

_TIME_PAIR_RE = re.compile(
    r"^\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\s*/\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\s*$"
)
_WEB_VAR_RE = re.compile(r'<p\s+id="([^"]+)">(.*?)</p>', re.IGNORECASE | re.DOTALL)
_MEDIA_EXT_RE = re.compile(r"\.(?:flac|mp3|wav|m4a|aac|ogg|opus|wma|ape|alac|mp4|mkv|avi|webm|mov)$", re.IGNORECASE)

_PLAYING_MARKERS = ("正在播放", "播放中", "playing")
_PAUSED_MARKERS = ("已暂停", "暂停", "paused")
_STOPPED_MARKERS = ("已停止", "停止", "stopped")

_PS_SMTC_SCRIPT = r"""
$ErrorActionPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager,Windows.Media.Control,ContentType=WindowsRuntime] | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await-WinRT($op, $resultType) {
    $task = $asTaskGeneric.MakeGenericMethod($resultType).Invoke($null, @($op))
    $task.Wait(1500) | Out-Null
    if ($task.IsCompleted) { return $task.Result }
    return $null
}

$mgr = Await-WinRT ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager]::RequestAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionManager])
if ($null -eq $mgr) { exit 0 }

while ($true) {
    $session = $mgr.GetCurrentSession()
    if ($null -ne $session) {
        $pb = $session.GetPlaybackInfo()
        $tl = $session.GetTimelineProperties()
        $props = Await-WinRT ($session.TryGetMediaPropertiesAsync()) ([Windows.Media.Control.GlobalSystemMediaTransportControlsSessionMediaProperties])
        $playing = ($null -ne $pb -and $pb.PlaybackStatus.ToString() -eq 'Playing')
        $pos = if ($null -ne $tl) { $tl.Position.TotalSeconds } else { 0.0 }
        $dur = if ($null -ne $tl) { $tl.EndTime.TotalSeconds } else { 0.0 }
        if ($playing -and $null -ne $tl -and $tl.LastUpdatedTime.Year -gt 2000) {
            $delta = ([DateTimeOffset]::UtcNow - $tl.LastUpdatedTime).TotalSeconds
            if ($delta -gt 0 -and $delta -lt 3600) { $pos += $delta }
        }
        $obj = @{
            active = $true
            playing = $playing
            title = if ($null -ne $props) { [string]$props.Title } else { '' }
            artist = if ($null -ne $props) { [string]$props.Artist } else { '' }
            position = [math]::Round([math]::Max(0.0, $pos), 3)
            duration = [math]::Round([math]::Max(0.0, $dur), 3)
        }
        Write-Output ($obj | ConvertTo-Json -Compress)
    } else {
        Write-Output '{"active":false,"playing":false,"title":"","artist":"","position":0,"duration":0}'
    }
    Start-Sleep -Milliseconds 250
}
"""


def _hms_to_seconds(h_str: str | None, m_str: str, s_str: str, ms_str: str | None) -> float:
    h = int(h_str or 0)
    m = int(m_str)
    s = int(s_str)
    frac = 0.0
    if ms_str:
        if len(ms_str) == 1:
            frac = int(ms_str) / 10.0
        elif len(ms_str) == 2:
            frac = int(ms_str) / 100.0
        else:
            frac = int(ms_str[:3]) / 1000.0
    return max(0.0, h * 3600.0 + m * 60.0 + s + frac)


def parse_mpchc_time_text(text: str) -> tuple[float, float, bool] | None:
    """解析 MPC-HC 状态栏时间文本（如 '00:35 / 04:08' 或 '00:35.420 / 04:08.100'）。

    返回 (position_seconds, duration_seconds, has_subsecond) 或 None。
    """
    m = _TIME_PAIR_RE.match(text or "")
    if not m:
        return None
    pos = _hms_to_seconds(m.group(1), m.group(2), m.group(3), m.group(4))
    dur = _hms_to_seconds(m.group(5), m.group(6), m.group(7), m.group(8))
    return pos, dur, bool(m.group(4))


def parse_mpchc_status_playing(status_text: str) -> bool | None:
    """从 MPC-HC 状态栏文本判断播放状态：True=播放中，False=暂停/停止，None=未知。"""
    low = (status_text or "").strip().lower()
    if not low:
        return None
    for marker in _PAUSED_MARKERS:
        if marker in low:
            return False
    for marker in _STOPPED_MARKERS:
        if marker in low:
            return False
    for marker in _PLAYING_MARKERS:
        if marker in low:
            return True
    return None


def _clean_mpchc_title(raw_title: str) -> str:
    title = (raw_title or "").strip()
    for suffix in (" - Media Player Classic", " - MPC-HC", " - MPC-BE"):
        if title.endswith(suffix):
            title = title[:-len(suffix)].strip()
    title = _MEDIA_EXT_RE.sub("", title).strip()
    return title


def _read_mpchc_web_config() -> tuple[bool, int]:
    """检查本机 MPC-HC 是否启用了 Web 接口（避免向未启用端口反复连接产生延迟）。"""
    if os.name != "nt":
        return False, 13579
    try:
        import winreg
        for subkey in (r"Software\MPC-HC\MPC-HC\Settings", r"Software\MPC-BE\Settings"):
            try:
                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, subkey) as key:
                    enabled, _ = winreg.QueryValueEx(key, "EnableWebServer")
                    if int(enabled or 0):
                        try:
                            port, _ = winreg.QueryValueEx(key, "WebServerPort")
                            return True, int(port or 13579)
                        except OSError:
                            return True, 13579
            except OSError:
                continue
    except Exception:
        pass
    return False, 13579


def probe_mpchc_web(port: int = 13579, timeout: float = 0.25) -> dict | None:
    """若开启了 MPC-HC Web 接口，直接读取毫秒级精准播放进度。"""
    url = f"http://127.0.0.1:{int(port)}/variables.html"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    fields = {m.group(1).strip().lower(): html.unescape(m.group(2).strip()) for m in _WEB_VAR_RE.finditer(body)}
    if "position" not in fields or "duration" not in fields:
        return None
    try:
        pos = max(0.0, float(fields["position"]) / 1000.0)
        dur = max(0.0, float(fields["duration"]) / 1000.0)
    except ValueError:
        return None
    state_code = str(fields.get("state", "")).strip()
    playing = state_code == "2" or parse_mpchc_status_playing(fields.get("statestring", "")) is True
    raw_file = fields.get("file") or ""
    return {
        "active": bool(dur > 0 or raw_file),
        "playing": playing,
        "title": _clean_mpchc_title(raw_file),
        "artist": "",
        "position": round(pos, 3),
        "duration": round(dur, 3),
        "subsecond": True,
        "source": "mpchc_web",
    }


def probe_mpchc_win32() -> dict | None:
    """纯 Win32 API 零配置读取运行中的 MPC-HC / MPC-BE 当前曲目、状态与时间轴。"""
    if os.name != "nt":
        return None
    user32 = ctypes.windll.user32
    WM_GETTEXT = 0x000D

    # 收集所有 MediaPlayerClassicW 顶层窗口（支持用户打开多个窗口时优先取正在播放的那个）
    hwnds: list[int] = []
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _collect_top(hwnd, _lp):
        cls_buf = ctypes.create_unicode_buffer(64)
        if user32.GetClassNameW(hwnd, cls_buf, 64) > 0 and cls_buf.value == "MediaPlayerClassicW":
            hwnds.append(int(hwnd))
        return True

    user32.EnumWindows(EnumWindowsProc(_collect_top), 0)
    if not hwnds:
        return None

    best: dict | None = None
    for hwnd in hwnds:
        title_buf = ctypes.create_unicode_buffer(512)
        user32.GetWindowTextW(hwnd, title_buf, 512)
        win_title = title_buf.value.strip()

        statics: list[tuple[int, str]] = []

        def _collect_child(ch, _lp):
            cls_buf = ctypes.create_unicode_buffer(32)
            if user32.GetClassNameW(ch, cls_buf, 32) > 0 and cls_buf.value == "Static":
                txt_buf = ctypes.create_unicode_buffer(512)
                length = user32.SendMessageW(ch, WM_GETTEXT, 512, ctypes.byref(txt_buf))
                if length > 0:
                    ctrl_id = int(user32.GetDlgCtrlID(ch))
                    statics.append((ctrl_id, txt_buf.value.strip()))
            return True

        user32.EnumChildWindows(hwnd, EnumWindowsProc(_collect_child), 0)

        parsed_time: tuple[float, float, bool] | None = None
        playing: bool | None = None
        meta_title = ""
        meta_artist = ""
        for idx, (cid, text) in enumerate(statics):
            if parsed_time is None:
                pt = parse_mpchc_time_text(text)
                if pt is not None:
                    parsed_time = pt
                    continue
            if playing is None:
                st = parse_mpchc_status_playing(text)
                if st is not None:
                    playing = st
                    continue
            if text in {"标题", "Title"} and idx + 1 < len(statics):
                nxt = statics[idx + 1][1]
                if nxt and nxt != "-":
                    meta_title = nxt
            elif text in {"作者", "艺术家", "Author", "Artist"} and idx + 1 < len(statics):
                nxt = statics[idx + 1][1]
                if nxt and nxt != "-":
                    meta_artist = nxt

        if parsed_time is None:
            continue
        pos, dur, has_sub = parsed_time
        cand = {
            "active": True,
            "playing": bool(playing) if playing is not None else False,
            "title": meta_title or _clean_mpchc_title(win_title),
            "artist": meta_artist,
            "position": round(pos, 3),
            "duration": round(dur, 3),
            "subsecond": has_sub,
            "source": "mpchc_win32",
        }
        if best is None or (cand["playing"] and not best["playing"]):
            best = cand
    return best


class MpcHcInterpolator:
    """针对 MPC-HC 整秒状态栏显示的亚秒级边界插值器（拖进度条/暂停/续播均自动对齐）。"""

    def __init__(self):
        self._last_raw_pos: float | None = None
        self._last_title: str = ""
        self._anchor_pos: float = 0.0
        self._anchor_mono: float = 0.0
        self._had_tick: bool = False

    def reset(self) -> None:
        self._last_raw_pos = None
        self._last_title = ""
        self._anchor_pos = 0.0
        self._anchor_mono = 0.0
        self._had_tick = False

    def refine(self, sample: dict, now: float) -> dict:
        out = dict(sample)
        pos = float(sample.get("position") or 0.0)
        dur = float(sample.get("duration") or 0.0)
        playing = bool(sample.get("playing"))
        title = str(sample.get("title") or "")
        subsecond = bool(sample.get("subsecond"))

        if subsecond:
            self._last_raw_pos = pos
            self._last_title = title
            self._anchor_pos = pos
            self._anchor_mono = now
            self._had_tick = True
            return out

        if title != self._last_title or self._last_raw_pos is None:
            self._last_title = title
            self._last_raw_pos = pos
            self._anchor_pos = pos
            self._anchor_mono = now
            self._had_tick = False
            return out

        if not playing:
            self._last_raw_pos = pos
            self._anchor_pos = pos
            self._anchor_mono = now
            self._had_tick = False
            return out

        if abs(pos - self._last_raw_pos) >= 0.01:
            # 捕捉到精确的秒数跳变时刻，作为亚秒插值新锚点！
            self._last_raw_pos = pos
            self._anchor_pos = pos
            self._anchor_mono = now
            self._had_tick = True
            out["position"] = round(pos, 3)
            return out

        # 同一个整数秒内平滑推进（最多推进 0.95 秒，避免暂停前或卡顿时跑过头）
        elapsed = max(0.0, min(0.95, now - self._anchor_mono))
        interp = self._anchor_pos + elapsed
        if dur > 0:
            interp = min(dur, interp)
        out["position"] = round(interp, 3)
        return out


class SmtcSyncWatcher:
    """后台多源伴奏进度采集器（同时支持 MPC-HC 原生追踪与 Windows SMTC），停止时立即清理子进程。"""

    def __init__(self, on_update: Callable[[dict], None]):
        self._on_update = on_update
        self._stop_event = threading.Event()
        self._process: subprocess.Popen | None = None
        self._smtc_thread: threading.Thread | None = None
        self._mpc_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_smtc: dict | None = None
        self._last_mpc: dict | None = None
        self._mpc_interp = MpcHcInterpolator()

    @property
    def running(self) -> bool:
        t1 = self._smtc_thread is not None and self._smtc_thread.is_alive()
        t2 = self._mpc_thread is not None and self._mpc_thread.is_alive()
        return t1 or t2

    def start(self) -> None:
        if os.name != "nt":
            return
        with self._lock:
            if self.running:
                return
            self._stop_event.clear()
            self._last_smtc = None
            self._last_mpc = None
            self._mpc_interp.reset()
            self._mpc_thread = threading.Thread(target=self._mpchc_loop, name="VoicePrompterMPCHC", daemon=True)
            self._mpc_thread.start()
            self._smtc_thread = threading.Thread(target=self._loop, name="VoicePrompterSMTC", daemon=True)
            self._smtc_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            proc, self._process = self._process, None
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _emit_best(self, source: str, payload: dict) -> None:
        with self._lock:
            if source == "mpc":
                self._last_mpc = payload
            else:
                self._last_smtc = payload
            mpc = self._last_mpc
            smtc = self._last_smtc

        # 仲裁优先级：正在播放的源优先；若 MPC-HC 活跃且 SMTC 未播放则用 MPC-HC
        chosen: dict | None = None
        if mpc and mpc.get("active") and mpc.get("playing"):
            chosen = mpc
        elif smtc and smtc.get("active") and smtc.get("playing"):
            chosen = smtc
        elif mpc and mpc.get("active"):
            chosen = mpc
        elif smtc and smtc.get("active"):
            chosen = smtc
        else:
            chosen = payload

        if chosen is payload or (source == "mpc" and chosen is mpc) or (source == "smtc" and chosen is smtc):
            out = dict(chosen)
            out.pop("subsecond", None)
            out["monotonic"] = time.monotonic()
            self._on_update(out)

    def _mpchc_loop(self) -> None:
        web_enabled, web_port = _read_mpchc_web_config()
        last_cfg_check = time.monotonic()
        was_active = False
        while not self._stop_event.is_set():
            now = time.monotonic()
            if now - last_cfg_check > 15.0:
                web_enabled, web_port = _read_mpchc_web_config()
                last_cfg_check = now
            sample = None
            if web_enabled:
                sample = probe_mpchc_web(web_port)
            if sample is None:
                sample = probe_mpchc_win32()
            if sample is not None:
                was_active = True
                refined = self._mpc_interp.refine(sample, time.monotonic())
                self._emit_best("mpc", refined)
            elif was_active:
                was_active = False
                self._mpc_interp.reset()
                self._emit_best(
                    "mpc",
                    {"active": False, "playing": False, "title": "", "artist": "", "position": 0.0, "duration": 0.0, "source": "mpchc"},
                )
            self._stop_event.wait(0.15)

    def _loop(self) -> None:
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", _PS_SMTC_SCRIPT],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                creationflags=creationflags,
            )
        except OSError:
            return
        with self._lock:
            if self._stop_event.is_set():
                try:
                    proc.terminate()
                except Exception:
                    pass
                return
            self._process = proc
        try:
            assert proc.stdout is not None
            for raw_line in iter(proc.stdout.readline, b""):
                if self._stop_event.is_set():
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("{"):
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(payload, dict):
                    payload["source"] = "smtc"
                    self._emit_best("smtc", payload)
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            with self._lock:
                if self._process is proc:
                    self._process = None
