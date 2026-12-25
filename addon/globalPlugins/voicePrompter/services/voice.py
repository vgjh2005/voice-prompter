"""零阻塞独立 64/32 位 NVDA 语音宿主管理路由（共享常驻宿主池 + 异步预热 + 近 0ms 发声）。

设计要点：
1. 100% 保留 64 位与 32 位 NVDA 全语音库兼容（OneCore / SAPI5 / SAPI4 / eSpeak / AiSound5 / Vocalizer / IBMTTS 等）；
2. 按 `(driver, output_device)` 共享单个常驻宿主进程，不再为普通话/粤语/提示/试听重复拉起 4 个进程；
3. 启动与预热全部在后台线程异步完成，绝不在按键或 UI 线程里阻塞等待子进程启动；
4. 宿主已热机时直接通过已打开管道写入 1 行 JSON（IPC 耗时 < 1ms）；尚未热机完成时立即返回 False，
   由调用方毫秒级回退到 NVDA 原生 speech.speak（0ms 响应），同时后台继续热机。
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from typing import Callable

try:
    import globalVars
    import synthDriverHandler
except ImportError:
    globalVars = None
    synthDriverHandler = None

try:
    from logHandler import log
except ImportError:
    import logging
    log = logging.getLogger(__name__)

from .jobs import attach as attach_job

HOST_READY_TIMEOUT = 20.0


@dataclass(frozen=True)
class SynthChoice:
    identifier: str
    label: str


@dataclass(frozen=True)
class VoiceChoice:
    identifier: str
    label: str
    synth: str
    voice: str
    language: str


def split_voice(identifier: str) -> tuple[str, str]:
    raw = (identifier or "").strip()
    if "|" in raw:
        synth, voice = raw.split("|", 1)
        if synth.strip():
            return synth.strip(), voice
    return "", ""


def is_local_proxy_driver(driver: str) -> bool:
    """检查驱动是否为 NVDA 32 位代理（SynthDriverProxy32），绝不在主进程实例化。"""
    try:
        mod = importlib.import_module("synthDrivers." + driver)
        return any(base.__name__ == "SynthDriverProxy32" for base in mod.SynthDriver.__mro__)
    except Exception:
        return False


def real_32bit_driver_name(driver: str) -> str:
    """读取 32 位代理驱动声明的真实驱动名（如 sapi4_32 -> sapi4）。"""
    try:
        mod = importlib.import_module("synthDrivers." + driver)
        name = str(getattr(mod.SynthDriver, "synthDriver32Name", "") or "")
        if name:
            return name
    except Exception:
        pass
    return driver[:-3] if driver.endswith("_32") else driver


def available_synths() -> list[SynthChoice]:
    if synthDriverHandler is None:
        return []
    try:
        return [SynthChoice(name, desc) for name, desc in synthDriverHandler.getSynthList()]
    except Exception as exc:
        log.warning(f"Voice Prompter 2 读取语音接口列表失败：{exc}")
        return []


def current_synth() -> str:
    if synthDriverHandler is None:
        return ""
    try:
        synth = synthDriverHandler.getSynth()
        return getattr(synth, "name", "") if synth is not None else ""
    except Exception:
        return ""


def _addon_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def _nvda_app_dir() -> str:
    if globalVars is not None and getattr(globalVars, "appDir", ""):
        return str(globalVars.appDir)
    return os.path.dirname(sys.executable)


def _find_addons_dir() -> str:
    try:
        from NVDAState import WritePaths
        if WritePaths.addonsDir:
            return str(WritePaths.addonsDir)
    except Exception:
        pass
    cfg_path = getattr(getattr(globalVars, "appArgs", None), "configPath", None) if globalVars else None
    if cfg_path:
        return os.path.join(str(cfg_path), "addons")
    return os.path.join(os.environ.get("APPDATA", ""), "nvda", "addons")


def _host_executable(bits32: bool) -> str:
    """优先使用启动快 10 倍的 onedir 目录版宿主，兼容旧 onefile 路径。"""
    root = _addon_root()
    if bits32:
        candidates = (
            os.path.join("voiceHost32", "VoicePrompterVoiceHost32", "VoicePrompterVoiceHost32.exe"),
            os.path.join("voiceHost32", "VoicePrompterVoiceHost32.exe"),
        )
    else:
        candidates = (
            os.path.join("voiceHost", "VoicePrompterVoiceHost", "VoicePrompterVoiceHost.exe"),
            os.path.join("voiceHost", "VoicePrompterVoiceHost.exe"),
        )
    for rel in candidates:
        p = os.path.join(root, rel)
        if os.path.isfile(p):
            return p
    return ""


def _nvda_x86_lib_dir(app_dir: str) -> str:
    try:
        from NVDAState import ReadPaths
        cand = os.path.join(str(ReadPaths.versionedLibX86Path), "synthDriverHost-runtime")
        if os.path.isdir(cand):
            return cand
    except Exception:
        pass
    lib_root = os.path.join(app_dir, "lib")
    if os.path.isdir(lib_root):
        try:
            for entry in sorted(os.scandir(lib_root), key=lambda e: e.name, reverse=True):
                for sub in (os.path.join("x86", "synthDriverHost-runtime"), "synthDriverHost-runtime"):
                    cand = os.path.join(entry.path, sub)
                    if os.path.isdir(cand):
                        return cand
        except OSError:
            pass
    for rel in ("synthDriverHost-x86", os.path.join("_synthDrivers32", "runtime"), "x86"):
        cand = os.path.join(app_dir, rel)
        if os.path.isdir(cand):
            return cand
    return ""


class VoiceHostClient:
    """单个 NVDA 语音驱动独立常驻子进程客户端。"""

    def __init__(self, driver: str, output_device: str = "default", ear_channel: str = "both"):
        self.driver = driver
        self.output_device = output_device or "default"
        self.ear_channel = ear_channel if ear_channel in {"both", "left", "right"} else "both"
        self._lock = threading.RLock()
        self._proc = None
        self._job = None
        self._starting = False
        self._ready = threading.Event()
        self._ready_error = ""
        self._voices: list[VoiceChoice] = []
        self._next_id = 0
        self._callbacks: dict[int, Callable[[bool, str, float], None]] = {}
        self._closed = False
        self._ever_spoke = False
        self.last_finished: dict | None = None
        self.last_error: str = ""

    @property
    def running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    @property
    def is_ready(self) -> bool:
        return self.running and self._ready.is_set() and not self._ready_error

    @property
    def cached_voices(self) -> list[VoiceChoice]:
        return list(self._voices)

    def start_async(self) -> None:
        """非阻塞启动宿主：如正在启动或已就绪则立即返回，绝不卡主线程。"""
        with self._lock:
            if self.is_ready or self._starting:
                return
            self._starting = True
        threading.Thread(target=self._start_worker, name=f"VP2VoiceStart-{self.driver}", daemon=True).start()

    def _start_worker(self) -> None:
        try:
            self.start()
        except Exception as exc:
            log.debug(f"异步预热语音宿主 {self.driver} 失败：{exc}")
        finally:
            with self._lock:
                self._starting = False

    def start(self) -> list[VoiceChoice]:
        with self._lock:
            if self.is_ready:
                return list(self._voices)
            if self.running:
                # 已经在启动中，等待就绪即可
                pass
            else:
                self._closed = False
                self._ready.clear()
                self._ready_error = ""
                bits32 = is_local_proxy_driver(self.driver)
                target_driver = real_32bit_driver_name(self.driver) if bits32 else self.driver
                exe = _host_executable(bits32)
                app_dir = _nvda_app_dir()
                if not exe:
                    raise RuntimeError(f"缺少 {'32 位' if bits32 else '64 位'}语音宿主程序，请使用完整安装包")
                cmd = [
                    exe,
                    "--nvda-dir", app_dir,
                    "--driver", target_driver,
                    "--addons-dir", _find_addons_dir(),
                    "--output-device", self.output_device,
                    "--ear-channel", self.ear_channel,
                ]
                if bits32:
                    lib_dir = _nvda_x86_lib_dir(app_dir)
                    if lib_dir:
                        cmd.extend(["--lib-dir", lib_dir])
                creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
                self._proc = subprocess.Popen(
                    cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                    bufsize=0, creationflags=creationflags,
                )
                self._job = attach_job(self._proc)
                threading.Thread(
                    target=self._read_loop, args=(self._proc,),
                    name=f"VP2Voice-{self.driver}", daemon=True,
                ).start()

        if not self._ready.wait(timeout=HOST_READY_TIMEOUT):
            self.close()
            raise RuntimeError(f"语音宿主 {self.driver} 启动超时")
        if self._ready_error:
            err = self._ready_error
            self.close()
            raise RuntimeError(err)
        return list(self._voices)

    def _send(self, payload: dict) -> bool:
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None or proc.stdin is None:
                return False
            try:
                raw = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                proc.stdin.write(raw)
                proc.stdin.flush()
                return True
            except OSError:
                return False

    def set_ear_channel(self, channel: str) -> None:
        if channel not in {"both", "left", "right"}:
            return
        self.ear_channel = channel
        if self.is_ready:
            self._send({"type": "setEarChannel", "channel": channel})

    def beep(self, freq: float = 880.0, duration_ms: int = 90, volume: float = 0.22) -> bool:
        if not self.is_ready:
            self.start_async()
            return False
        return self._send({"type": "beep", "freq": freq, "durationMs": duration_ms, "volume": volume})

    def speak_if_ready(
        self,
        text: str,
        *,
        voice: str = "",
        rate: int = 50,
        pitch: int = 50,
        volume: int = 100,
        ear_channel: str | None = None,
        callback: Callable[[bool, str, float], None] | None = None,
    ) -> bool:
        """零阻塞播报：已热机直接 <1ms 发声；未热机则后台异步拉起并立即返回 False 供瞬时兜底。"""
        if not self.is_ready:
            self.start_async()
            return False
        with self._lock:
            self._next_id += 1
            req_id = self._next_id
            if callback is not None:
                self._callbacks[req_id] = callback
        payload = {
            "type": "speak", "id": req_id, "text": text,
            "voice": voice, "rate": int(rate), "pitch": int(pitch), "volume": int(volume),
        }
        if ear_channel in {"both", "left", "right"}:
            payload["earChannel"] = ear_channel
        if self._ever_spoke:
            # 某些语音驱动（如 NewAISound）在音频缓冲尚未排空时就会先回调 finished，
            # 新播报前显式发一次 cancel 防止同一语音库新旧两句叠声。
            self._send({"type": "cancel"})
        self._ever_spoke = True
        ok = self._send(payload)
        if not ok:
            with self._lock:
                self._callbacks.pop(req_id, None)
        return ok

    def cancel(self) -> None:
        if self.is_ready:
            self._send({"type": "cancel"})

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._starting = False
            proc, self._proc = self._proc, None
            job, self._job = self._job, None
            pending = list(self._callbacks.values())
            self._callbacks.clear()
        if proc is not None:
            try:
                if proc.poll() is None and proc.stdin is not None:
                    proc.stdin.write(b'{"type":"shutdown"}\n')
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.2)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        if job is not None:
            job.close()
        for cb in pending:
            try:
                cb(False, "语音宿主已关闭", 0.0)
            except Exception:
                pass

    def _read_loop(self, proc) -> None:
        try:
            if proc.stdout is None:
                return
            for raw_line in iter(proc.stdout.readline, b""):
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kind = msg.get("type")
                if kind == "ready":
                    choices = []
                    for item in msg.get("voices") or []:
                        vid = str(item.get("id", ""))
                        vname = str(item.get("name", vid))
                        vlang = str(item.get("language", ""))
                        choices.append(VoiceChoice(f"{self.driver}|{vid}", vname, self.driver, vid, vlang))
                    self._voices = choices
                    self._ready.set()
                elif kind == "finished":
                    req_id = msg.get("id")
                    dur = float(msg.get("duration", 0.0) or 0.0)
                    self.last_finished = dict(msg)
                    with self._lock:
                        cb = self._callbacks.pop(req_id, None)
                    if cb:
                        cb(True, "", dur)
                elif kind == "error":
                    req_id = msg.get("id")
                    err_msg = str(msg.get("message", "语音播放失败"))
                    self.last_error = err_msg
                    if not self._ready.is_set():
                        self._ready_error = err_msg
                        self._ready.set()
                    else:
                        with self._lock:
                            cb = self._callbacks.pop(req_id, None)
                        if cb:
                            cb(False, err_msg, 0.0)
        finally:
            if not self._ready.is_set():
                self._ready_error = self._ready_error or "语音宿主提前退出"
                self._ready.set()


class VoiceRouter:
    """共享常驻语音宿主池：按 (driver, output_device) 复用同一进程，绝不阻塞主线程。"""

    def __init__(self, voice_getter: Callable[[str], str], device_getter: Callable[[], str], ear_getter: Callable[[], str]):
        self._voice_getter = voice_getter
        self._device_getter = device_getter
        self._ear_getter = ear_getter
        self._pool: dict[tuple[str, str], VoiceHostClient] = {}
        self._lock = threading.RLock()

    def _resolve_target(self, language: str) -> tuple[str, str]:
        ident = self._voice_getter(language)
        driver, voice_id = split_voice(ident)
        if not driver:
            driver = current_synth() or "oneCore"
            voice_id = ""
        return driver, voice_id

    def uses_independent_host(self, language: str) -> bool:
        """用户显式选择了独立音色、独立输出设备或单耳声道时才需要独立宿主；否则可直接 0ms 走 NVDA。"""
        ident = (self._voice_getter(language) or "").strip()
        out_dev = (self._device_getter() or "default").strip()
        ear_ch = (self._ear_getter() or "both").strip()
        return bool(ident) or out_dev != "default" or ear_ch != "both"

    def _get_or_create_client(self, driver: str, out_dev: str, ear_ch: str) -> VoiceHostClient:
        key = (driver, out_dev)
        with self._lock:
            client = self._pool.get(key)
            if client is None or (not client.running and not client._starting):
                if client is not None:
                    client.close()
                client = VoiceHostClient(driver, output_device=out_dev, ear_channel=ear_ch)
                self._pool[key] = client
            return client

    def prepare_async(self, language: str) -> None:
        """后台异步预热宿主，绝不卡顿主线程。"""
        if not self.uses_independent_host(language):
            return
        driver, _ = self._resolve_target(language)
        out_dev = self._device_getter() or "default"
        ear_ch = self._ear_getter() or "both"
        client = self._get_or_create_client(driver, out_dev, ear_ch)
        client.start_async()

    def speak(
        self,
        language: str,
        text: str,
        *,
        rate: int = 50,
        pitch: int = 50,
        volume: int = 100,
        ear_override: str | None = None,
        callback: Callable[[bool, str, float], None] | None = None,
    ) -> bool:
        """尝试零阻塞独立宿主发声；未热机或未启用独立宿主时立即返回 False 由 NVDA 0ms 兜底。"""
        driver, voice_id = self._resolve_target(language)
        out_dev = self._device_getter() or "default"
        ear_ch = ear_override or (self._ear_getter() or "both")
        target_key = (driver, out_dev)
        # 绝不允许两个不同语音宿主同时发声：切到新驱动/新声卡播报前先打断池中其他所有语音宿主！
        with self._lock:
            other_clients = [c for k, c in self._pool.items() if k != target_key]
        for other in other_clients:
            other.cancel()
        client = self._get_or_create_client(driver, out_dev, ear_ch)
        return client.speak_if_ready(
            text, voice=voice_id, rate=rate, pitch=pitch, volume=volume,
            ear_channel=ear_ch, callback=callback,
        )

    def beep(self, language: str = "zh") -> bool:
        driver, _ = self._resolve_target(language)
        out_dev = self._device_getter() or "default"
        ear_ch = self._ear_getter() or "both"
        client = self._get_or_create_client(driver, out_dev, ear_ch)
        return client.beep()

    def cancel(self, language: str | None = None) -> None:
        with self._lock:
            clients = list(self._pool.values())
        for client in clients:
            client.cancel()

    def apply_ear_channel(self, channel: str) -> None:
        with self._lock:
            for client in self._pool.values():
                client.set_ear_channel(channel)

    def close(self) -> None:
        with self._lock:
            clients = list(self._pool.values())
            self._pool.clear()
        for client in clients:
            client.close()

    def close_async(self) -> None:
        """立即摘除旧宿主避免后续播报命中垂死管道，旧进程在后台安全关闭。"""
        with self._lock:
            clients = list(self._pool.values())
            self._pool.clear()
        if not clients:
            return
        def _cleanup():
            for client in clients:
                client.close()
        threading.Thread(target=_cleanup, name="VP2VoiceClose", daemon=True).start()

    def describe(self, language: str) -> str:
        driver, voice_id = self._resolve_target(language)
        return f"{driver}:{voice_id}" if voice_id else driver

    def list_voices_for_driver(self, driver: str, output_device: str = "default") -> list[VoiceChoice]:
        """若池里已有热机宿主直接 0ms 返回音色列表；否则临时后台拉起一次并缓存进池。"""
        out_dev = output_device or "default"
        ear_ch = self._ear_getter() or "both"
        client = self._get_or_create_client(driver, out_dev, ear_ch)
        if client.is_ready and client.cached_voices:
            return client.cached_voices
        return client.start()
