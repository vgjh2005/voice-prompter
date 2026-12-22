"""Windows SMTC 媒体播放进度实时同步器（零第三方 Python 包，直接调用系统 WinRT）。

支持自动跟踪网易云音乐、QQ 音乐、酷狗、Foobar2000、VLC、Edge/Chrome 网页伴奏等
任何接入 Windows 媒体控制（SMTC）的播放器当前播放歌名与精确秒数，用于伴奏模式开唱前提前提词。
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Callable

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


class SmtcSyncWatcher:
    """后台轻量化 SMTC 进度采集器，停止时立即清理子进程。"""

    def __init__(self, on_update: Callable[[dict], None]):
        self._on_update = on_update
        self._stop_event = threading.Event()
        self._process: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if os.name != "nt":
            return
        with self._lock:
            if self.running:
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, name="VoicePrompterSMTC", daemon=True)
            self._thread.start()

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
                    payload["monotonic"] = time.monotonic()
                    self._on_update(payload)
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
