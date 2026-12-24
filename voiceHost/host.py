"""Voice Prompter 2.0 独立 64/32 位 NVDA 语音驱动宿主。

100% 兼容所有 NVDA 内置与第三方 64/32 位语音库（OneCore、SAPI5、SAPI4、eSpeak、
AiSound5、Vocalizer、IBMTTS、NaturalVoiceSAPIAdapter 等），并新增：
1. 独立音频输出设备指定（`--output-device`）；
2. 无侵入 `nvwave.WavePlayer` 声道包装（`--ear-channel both|left|right`），
   让所有走 `nvwave` 的单/双声道语音库均支持左耳/右耳单耳耳返，不走 `nvwave` 的旧驱动自动无感降级；
3. 内置轻柔进唱提示音（`beep`），同样遵循输出设备与单耳声道设置。
"""
from __future__ import annotations

import argparse
import array
import ctypes
import ctypes.wintypes  # noqa: F401
import importlib
import importlib.machinery
import importlib.util
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
import traceback
import types
from collections import namedtuple

PROTOCOL = 2


def route_pcm16_ear_channel(data: bytes, source_channels: int, ear_channel: str) -> bytes:
    """将 16-bit PCM 按 ear_channel（both/left/right）转为双声道或单耳静音输出。"""
    if not data or ear_channel == "both":
        return data
    samples = array.array("h")
    usable = len(data) - (len(data) % 2)
    if usable <= 0:
        return data
    samples.frombytes(data[:usable])
    if source_channels == 1:
        # 单声道扩双声道：[s] -> [s, 0]（左耳）或 [0, s]（右耳）
        out = array.array("h", [0]) * (len(samples) * 2)
        if ear_channel == "left":
            out[0::2] = samples
        else:
            out[1::2] = samples
        return out.tobytes()
    if source_channels == 2:
        if ear_channel == "left":
            for i in range(1, len(samples), 2):
                samples[i] = 0
        else:
            for i in range(0, len(samples), 2):
                samples[i] = 0
        return samples.tobytes()
    return data


def generate_cue_beep_pcm16(
    freq: float = 880.0,
    duration_ms: int = 90,
    sample_rate: int = 22050,
    volume: float = 0.22,
    ear_channel: str = "both",
) -> bytes:
    """生成带淡入淡出的柔和进唱提示音（16-bit 立体声 PCM），避免爆音。"""
    count = max(64, int(sample_rate * max(20, min(400, int(duration_ms))) / 1000.0))
    fade = max(16, int(count * 0.2))
    amp = max(0.02, min(0.8, float(volume))) * 32767.0
    mono = array.array("h", [0]) * count
    two_pi_f = 2.0 * math.pi * float(freq)
    for i in range(count):
        env = 1.0
        if i < fade:
            env = i / fade
        elif i >= count - fade:
            env = (count - 1 - i) / fade
        val = int(round(math.sin(two_pi_f * (i / sample_rate)) * amp * env))
        mono[i] = max(-32767, min(32767, val))
    if ear_channel in {"left", "right"}:
        return route_pcm16_ear_channel(mono.tobytes(), 1, ear_channel)
    stereo = array.array("h", [0]) * (count * 2)
    stereo[0::2] = mono
    stereo[1::2] = mono
    return stereo.tobytes()


class ProtocolOutput:
    """独占原始 stdout 写 NDJSON 协议；第三方原生打印重定向到 stderr。"""

    def __init__(self):
        protocol_fd = os.dup(1)
        os.dup2(2, 1)
        sys.stdout = sys.stderr
        self._stream = os.fdopen(protocol_fd, "w", encoding="utf-8", newline="\n", buffering=1)
        self._lock = threading.Lock()

    def send(self, message: dict) -> None:
        line = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            self._stream.write(line + "\n")
            self._stream.flush()


class EarChannelState:
    def __init__(self, initial: str = "both"):
        self.channel = initial if initial in {"both", "left", "right"} else "both"
        self.hook_used = False
        self.feed_bytes = 0
        self.feed_nonzero = False


def _extract_feed_bytes(data, size) -> bytes:
    """兼容 NVDA 各驱动传入的 bytes / memoryview / ctypes 数组 / c_void_p 指针。"""
    if data is None:
        return b""
    if isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
        return raw[: int(size)] if (size is not None and int(size) >= 0) else raw
    if isinstance(data, (ctypes.c_void_p, int)):
        addr = data.value if isinstance(data, ctypes.c_void_p) else int(data)
        if not addr or not size or int(size) <= 0:
            return b""
        return ctypes.string_at(addr, int(size))
    if isinstance(data, ctypes._Pointer):
        if not data or not size or int(size) <= 0:
            return b""
        return ctypes.string_at(data, int(size))
    try:
        mv = memoryview(data).cast("B")
        return bytes(mv[: int(size)]) if (size is not None and int(size) >= 0) else bytes(mv)
    except Exception:
        raw = bytes(data)
        return raw[: int(size)] if (size is not None and int(size) >= 0) else raw


def install_nvwave_ear_hook(nvwave_mod, ear_state: EarChannelState) -> None:
    """无侵入包装 nvwave.WavePlayer：支持单/双声道 NVDA 语音库的左/右单耳路由。"""
    orig_player = getattr(nvwave_mod, "WavePlayer", None)
    if orig_player is None or getattr(orig_player, "_vp2_wrapped", False):
        return

    class RoutedWavePlayer(orig_player):
        _vp2_wrapped = True

        def __init__(self, channels, samplesPerSec, bitsPerSample, *args, **kwargs):
            self._vp2_src_channels = int(channels)
            self._vp2_bits = int(bitsPerSample)
            # 当源语音是单声道且用户希望随时支持单耳输出时，底层以双声道打开播放器；
            # 这样在 both 模式下左右等幅输出，切到 left/right 时无需重建播放器即可实时静音另一耳！
            open_channels = 2 if (self._vp2_src_channels == 1 and self._vp2_bits == 16) else self._vp2_src_channels
            self._vp2_upmixed = open_channels == 2 and self._vp2_src_channels == 1
            super().__init__(open_channels, samplesPerSec, bitsPerSample, *args, **kwargs)

        def feed(self, data, size=None, onDone=None):
            if self._vp2_bits == 16 and data is not None and (size is None or int(size) > 0):
                raw = _extract_feed_bytes(data, size)
                if raw:
                    ear_state.hook_used = True
                    ear_state.feed_bytes += len(raw)
                    if not ear_state.feed_nonzero and any(raw):
                        ear_state.feed_nonzero = True
                    ch = ear_state.channel
                    if ch in {"left", "right"}:
                        out_bytes = route_pcm16_ear_channel(raw, self._vp2_src_channels, ch)
                    elif self._vp2_upmixed:
                        # 源是单声道但播放器是双声道：both 模式复制到双耳
                        usable = len(raw) - (len(raw) % 2)
                        if usable > 0:
                            mono = array.array("h")
                            mono.frombytes(raw[:usable])
                            stereo = array.array("h", [0]) * (len(mono) * 2)
                            stereo[0::2] = mono
                            stereo[1::2] = mono
                            out_bytes = stereo.tobytes()
                        else:
                            out_bytes = raw
                    else:
                        out_bytes = raw
                    return super().feed(out_bytes, len(out_bytes), onDone)
            return super().feed(data, size, onDone)

    nvwave_mod.WavePlayer = RoutedWavePlayer


class Runtime:
    """加载 NVDA 自身语音模块与第三方语音插件所需的最小无界面环境。"""

    def __init__(self, app_dir, addons_dir, language, output_device, config_dir, lib_dir="", ear_channel="both", driver_name=""):
        self.app_dir = app_dir
        self.addons_dir = addons_dir
        self.language = language or "en"
        self.output_device = output_device or "default"
        self.config_dir = config_dir
        self.lib_dir = lib_dir
        self.driver_name = driver_name or ""
        self.ear_state = EarChannelState(ear_channel)
        self._native_log_callback = None
        self._addon_infos = []
        self._initialised = False
        self._callback_queue = None
        self._callback_thread = None
        self.nvwave = None
        self._beep_player = None

    def setup(self):
        if self._initialised:
            return
        self._initialised = True
        sys.dont_write_bytecode = True
        sys.frozen = True
        library_zip = os.path.join(self.app_dir, "library.zip")
        for path in (
            self.app_dir, library_zip, self.lib_dir,
            os.path.join(self.lib_dir or "", "library.zip"),
        ):
            if path and path in sys.path:
                sys.path.remove(path)
        sys.path.insert(0, library_zip)
        if self.lib_dir and os.path.isdir(self.lib_dir):
            lib_zip = os.path.join(self.lib_dir, "library.zip")
            if os.path.isfile(lib_zip):
                sys.path.insert(1, lib_zip)
            sys.path.append(self.lib_dir)
            try:
                os.add_dll_directory(self.lib_dir)
            except (AttributeError, OSError):
                pass
        else:
            sys.path.insert(0, self.app_dir)

        self._preload_frozen_extensions()

        import globalVars
        globalVars.appDir = self.app_dir
        globalVars.appPid = os.getpid()
        globalVars.appArgs.configPath = self.config_dir

        import config
        config.initialize()
        config.conf["audio"]["outputDevice"] = self.output_device
        config.conf["speech"]["autoLanguageSwitching"] = False
        if self.lib_dir and not os.environ.get("VP_SAPI4_WASAPI"):
            try:
                config.conf["speech"]["useWASAPIForSAPI4"] = False
            except Exception:
                config.conf["speech"]["useWASAPIForSAPI4"] = "disabled"

        import languageHandler
        try:
            languageHandler.setLanguage(self.language)
        except Exception:
            languageHandler.setLanguage("en")

        speech = types.ModuleType("speech")
        speech.__path__ = [os.path.join(library_zip, "speech")]
        speech.CHUNK_SEPARATOR = "  "
        speech.cancelSpeech = lambda: None
        sys.modules["speech"] = speech

        self._install_stubs()

        import synthDriverHandler
        import speech.commands
        speech.commands = sys.modules["speech.commands"]
        from speech.types import SpeechSequence
        speech.SpeechSequence = SpeechSequence
        self.synth_driver_handler = synthDriverHandler
        self.commands = speech.commands

        import synthDrivers
        self._discover_addons(synthDrivers)
        if self.lib_dir:
            try:
                import buildVersion
                if buildVersion.version_year >= 2026:
                    buildVersion.version_year = 2025
            except Exception:
                pass
            drivers32 = os.path.join(self.app_dir, "_synthDrivers32")
            if os.path.isdir(drivers32) and drivers32 not in synthDrivers.__path__:
                synthDrivers.__path__.insert(0, drivers32)
            try:
                import winBindings
                binding32 = os.path.join(self.lib_dir, "library.zip", "winBindings")
                if os.path.isfile(os.path.join(self.lib_dir, "library.zip")) and binding32 not in winBindings.__path__:
                    winBindings.__path__.append(binding32)
            except ImportError:
                pass
            self._import_comtypes_from_lib()

        if self.lib_dir and self.driver_name == "sapi5":
            # 先按 32 位生成并缓存 comtypes.gen 中的 SpeechLib（24 字节 32 位 SPEVENT），
            # 再追加 NVDA 公共 comInterfaces 搜索路径供 Accessibility/stdole 等通用接口使用。
            try:
                comtypes_client = importlib.import_module("comtypes.client")
                sys.modules["comInterfaces.SpeechLib"] = comtypes_client.GetModule(
                    r"c:\windows\system32\speech\common\sapi.dll",
                )
            except Exception:
                pass
        try:
            import monkeyPatches.comtypesMonkeyPatches as comtypes_patches
            comtypes_patches.appendComInterfacesToGenSearchPath()
        except ImportError:
            pass

        import nvwave
        nvwave.initialize()
        install_nvwave_ear_hook(nvwave, self.ear_state)
        self.nvwave = nvwave

    def play_beep(self, freq: float = 880.0, duration_ms: int = 90, volume: float = 0.22) -> bool:
        if self.nvwave is None:
            return False
        try:
            if self._beep_player is None:
                self._beep_player = self.nvwave.WavePlayer(
                    channels=2, samplesPerSec=22050, bitsPerSample=16,
                    outputDevice=self.output_device,
                )
            pcm = generate_cue_beep_pcm16(
                freq=freq, duration_ms=duration_ms, sample_rate=22050,
                volume=volume, ear_channel=self.ear_state.channel,
            )
            self._beep_player.feed(pcm)
            self._beep_player.idle()
            return True
        except Exception:
            return False

    def _import_comtypes_from_lib(self):
        if "comtypes" in sys.modules:
            return
        lib_zip = os.path.join(self.lib_dir or "", "library.zip")
        if not os.path.isfile(lib_zip):
            return
        import zipimport
        try:
            importer = zipimport.zipimporter(lib_zip)
            spec = importer.find_spec("comtypes")
            if spec is None:
                return
            module = importlib.util.module_from_spec(spec)
            sys.modules["comtypes"] = module
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop("comtypes", None)

    def _preload_frozen_extensions(self):
        base = getattr(sys, "_MEIPASS", "") or os.path.dirname(sys.executable)
        for name in ("winsound", "unicodedata", "_socket", "select", "_bz2", "_lzma", "_hashlib", "_decimal"):
            try:
                __import__(name)
                continue
            except ImportError:
                pass
            pyd = os.path.join(base, name + ".pyd")
            if not os.path.isfile(pyd):
                continue
            try:
                loader = importlib.machinery.ExtensionFileLoader(name, pyd)
                spec = importlib.util.spec_from_file_location(name, pyd, loader=loader)
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
            except Exception:
                sys.modules.pop(name, None)

    def _install_stubs(self):
        import globalVars

        addon_handler = types.ModuleType("addonHandler")
        addon_handler.initTranslation = lambda: None
        AddonInfo = namedtuple("AddonInfo", "name path")
        if self.addons_dir and os.path.isdir(self.addons_dir):
            for entry in sorted(os.scandir(self.addons_dir), key=lambda item: item.name):
                if not entry.is_dir() or entry.name.endswith((".delete", ".pendingInstall")):
                    continue
                name = entry.name
                manifest = os.path.join(entry.path, "manifest.ini")
                if os.path.isfile(manifest):
                    try:
                        with open(manifest, encoding="utf-8-sig", errors="replace") as stream:
                            for line in stream:
                                key, sep, value = line.partition("=")
                                if sep and key.strip().lower() == "name":
                                    name = value.strip().strip('"')
                                    break
                    except OSError:
                        pass
                self._addon_infos.append(AddonInfo(name, entry.path))
        addon_handler.getRunningAddons = lambda: iter(self._addon_infos)
        addon_handler.getAvailableAddons = lambda **kwargs: iter(self._addon_infos)
        addon_handler.getCodeAddon = lambda *args, **kwargs: None
        sys.modules["addonHandler"] = addon_handler

        character_processing = types.ModuleType("characterProcessing")
        character_processing.processSpeechSymbol = lambda language, symbol: symbol
        sys.modules["characterProcessing"] = character_processing

        queue_handler = types.ModuleType("queueHandler")
        queue_handler.eventQueue = object()
        self._callback_queue = queue.Queue()

        def _callback_worker():
            while True:
                item = self._callback_queue.get()
                if item is None:
                    return
                fn, args, kwargs = item
                if getattr(fn, "__name__", "") == "findAndSetNextSynth":
                    continue
                try:
                    fn(*args, **kwargs)
                except Exception as error:
                    print(f"voice host callback error: {error!r}", file=sys.stderr)

        self._callback_thread = threading.Thread(target=_callback_worker, name="VP2HostCallbacks", daemon=True)
        self._callback_thread.start()
        queue_handler.queueFunction = lambda _q, fn, *a, **kw: self._callback_queue.put((fn, a, kw)) if self._callback_queue else None
        sys.modules["queueHandler"] = queue_handler

        speech_dict_handler = types.ModuleType("speechDictHandler")
        speech_dict_handler.loadVoiceDict = lambda synth: None
        sys.modules["speechDictHandler"] = speech_dict_handler

        settings_ring = types.ModuleType("synthSettingsRing")
        class SynthSettingsRing:
            def __init__(self, *args, **kwargs):
                pass
            def updateSupportedSettings(self, synth):
                pass
        settings_ring.SynthSettingsRing = SynthSettingsRing
        sys.modules["synthSettingsRing"] = settings_ring
        globalVars.settingsRing = SynthSettingsRing()

        nvda_helper = types.ModuleType("NVDAHelper")
        nvda_helper.__path__ = [os.path.join(self.app_dir, "library.zip", "NVDAHelper")]
        def get_helper_local_win10_dll():
            from NVDAState import ReadPaths
            return ctypes.windll[ReadPaths.nvdaHelperLocalWin10Dll]
        nvda_helper.getHelperLocalWin10Dll = get_helper_local_win10_dll
        sys.modules["NVDAHelper"] = nvda_helper

        # 为 nvwave._scheduleIdleCheck 提供无 wx 依赖的 core.callLater 桩，避免 32 位 sapi5 触发 import wx 崩溃。
        core_mod = types.ModuleType("core")

        class NVDANotInitializedError(Exception):
            pass

        class _CallLaterHandle:
            def __init__(self, delay_ms, fn, args, kwargs):
                self._timer = threading.Timer(max(0.0, float(delay_ms) / 1000.0), self._run)
                self._timer.daemon = True
                self._fn = fn
                self._args = args
                self._kwargs = kwargs
                self._timer.start()

            def _run(self):
                try:
                    self._fn(*self._args, **self._kwargs)
                except Exception as error:
                    print(f"voice host callLater error: {error!r}", file=sys.stderr)

            def Stop(self):
                try:
                    self._timer.cancel()
                except Exception:
                    pass

            stop = Stop

        core_mod.NVDANotInitializedError = NVDANotInitializedError
        core_mod.callLater = lambda delay, fn, *a, **kw: _CallLaterHandle(delay, fn, a, kw)
        sys.modules["core"] = core_mod

    def initialize_native_helper(self):
        if self._native_log_callback is not None:
            return
        from ctypes import WINFUNCTYPE, c_long, c_wchar_p, c_void_p, cast, POINTER
        import NVDAHelper.localLib as local_lib
        callback = WINFUNCTYPE(c_long, c_long, c_long, c_wchar_p)(lambda level, pid, message: 0)
        pointer = cast(getattr(local_lib.dll, "_nvdaControllerInternal_logMessage"), POINTER(c_void_p))
        pointer.contents.value = cast(callback, c_void_p).value
        self._native_log_callback = callback
        local_lib.nvdaHelperLocal_initialize(False)

    def _discover_addons(self, synth_drivers):
        if not self.addons_dir:
            return
        for info in self._addon_infos:
            drivers_dir = os.path.join(info.path, "synthDrivers")
            if os.path.isdir(drivers_dir):
                synth_drivers.__path__.insert(0, drivers_dir)
            if info.path not in sys.path:
                sys.path.insert(0, info.path)

    def cleanup(self):
        if self._beep_player is not None:
            try:
                self._beep_player.close()
            except Exception:
                pass
            self._beep_player = None
        if self._callback_queue is not None:
            try:
                self._callback_queue.put(None)
            except Exception:
                pass
        if self._callback_thread is not None and self._callback_thread.is_alive():
            try:
                self._callback_thread.join(timeout=1.0)
            except Exception:
                pass
        if self.nvwave is not None:
            try:
                self.nvwave.terminate()
            except Exception:
                pass
            self.nvwave = None
        if self._native_log_callback is not None:
            try:
                import NVDAHelper.localLib as local_lib
                local_lib.nvdaHelperLocal_terminate()
            except Exception:
                pass
        shutil.rmtree(self.config_dir, ignore_errors=True)


class VoiceHost:
    def __init__(self, runtime, driver_name: str, protocol):
        self.runtime = runtime
        self.driver_name = driver_name
        self.protocol = protocol
        self.instance = None
        self._state_lock = threading.Lock()
        self.active_id = None
        self._draining = False
        self._active_started = 0.0
        self.voices = []
        self._started = time.monotonic()
        self._supported_cache: set[str] = set()
        self._applied_cache: dict[str, object] = {}

    def _send(self, kind: str, **fields) -> None:
        msg = {"type": kind, "protocol": PROTOCOL}
        msg.update(fields)
        self.protocol.send(msg)

    def _on_index_reached(self, synth=None, index=None):
        if self.driver_name == "sapi5" and getattr(self.instance, "player", None) is not None:
            # SAPI5 WASAPI 模式下 Bookmark 先于 sonicStream.flush() 和 player.idle() 触发；
            # 交由 _on_done 在排空播放器后再发送 finished，避免截断结尾 0.5 秒语音。
            return
        with self._state_lock:
            if synth is not self.instance or self.active_id is None or index != self.active_id:
                return
            req_id, self.active_id = self.active_id, None
            elapsed = round(max(0.0, time.monotonic() - self._active_started), 3)
            pcm_bytes = self.runtime.ear_state.feed_bytes
            pcm_nonzero = self.runtime.ear_state.feed_nonzero
        self._send("finished", id=req_id, duration=elapsed, pcmBytes=pcm_bytes, pcmNonZero=pcm_nonzero)

    def _on_done(self, synth=None):
        if synth is not self.instance:
            return
        if self.driver_name == "sapi5" and not getattr(self.instance, "_isCancelling", False):
            player = getattr(self.instance, "player", None)
            if player is not None:
                # 在锁外等待 WASAPI 硬件缓冲彻底排空，且可被 cancel()->player.stop() 毫秒级打断。
                try:
                    player.idle()
                except Exception:
                    pass
        with self._state_lock:
            if synth is not self.instance:
                return
            self._draining = False
            if self.active_id is None:
                return
            last_idx = getattr(self.instance, "lastIndex", None)
            if last_idx != self.active_id and time.monotonic() - self._active_started < 0.05:
                return
            req_id, self.active_id = self.active_id, None
            elapsed = round(max(0.0, time.monotonic() - self._active_started), 3)
            pcm_bytes = self.runtime.ear_state.feed_bytes
            pcm_nonzero = self.runtime.ear_state.feed_nonzero
        self._send("finished", id=req_id, duration=elapsed, pcmBytes=pcm_bytes, pcmNonZero=pcm_nonzero)

    def start(self):
        runtime = self.runtime
        if self.driver_name == "oneCore":
            runtime.initialize_native_helper()
        module = importlib.import_module("synthDrivers." + self.driver_name)
        self.instance = module.SynthDriver()
        self.instance.initSettings()
        runtime.synth_driver_handler.synthIndexReached.register(self._on_index_reached)
        runtime.synth_driver_handler.synthDoneSpeaking.register(self._on_done)
        for voice_id, info in self.instance.availableVoices.items():
            self.voices.append({
                "id": voice_id,
                "name": str(getattr(info, "displayName", voice_id)),
                "language": getattr(info, "language", None) or "",
            })
        settings_list = [s.id for s in getattr(self.instance, "supportedSettings", ())]
        self._supported_cache = set(settings_list)
        self._applied_cache.clear()
        self._send(
            "ready",
            driver=self.driver_name,
            pid=os.getpid(),
            voices=self.voices,
            settings=settings_list,
            earChannel=runtime.ear_state.channel,
            startup_seconds=round(time.monotonic() - self._started, 3),
        )

    def serve(self):
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                request = json.loads(line)
            except Exception as exc:
                self._send("error", id=None, code="bad_json", message=str(exc))
                continue
            kind = request.get("type")
            if kind == "speak":
                self.speak(request)
            elif kind == "cancel":
                self.cancel(request)
            elif kind == "setEarChannel":
                ch = str(request.get("channel", "both"))
                if ch in {"both", "left", "right"}:
                    self.runtime.ear_state.channel = ch
                self._send("earChannel", channel=self.runtime.ear_state.channel, hookUsed=self.runtime.ear_state.hook_used)
            elif kind == "beep":
                ok = self.runtime.play_beep(
                    freq=float(request.get("freq", 880.0)),
                    duration_ms=int(request.get("durationMs", 90)),
                    volume=float(request.get("volume", 0.22)),
                )
                self._send("beeped", ok=ok)
            elif kind == "ping":
                self._send("pong")
            elif kind == "shutdown":
                self._send("bye")
                break
            else:
                self._send("error", id=request.get("id"), code="unknown_command", message=str(kind))

    def _apply_settings(self, request):
        instance = self.instance
        supported = self._supported_cache or {s.id for s in getattr(instance, "supportedSettings", ())}
        applied = []
        unsupported = []
        ear = request.get("earChannel")
        if ear in {"both", "left", "right"} and self.runtime.ear_state.channel != ear:
            self.runtime.ear_state.channel = ear
        voice = request.get("voice") or ""
        if voice and "voice" in supported:
            if self._applied_cache.get("voice") != voice and getattr(instance, "voice", None) != voice:
                instance.voice = voice
                supported = {s.id for s in getattr(instance, "supportedSettings", ())}
                self._supported_cache = supported
                self._applied_cache = {"voice": voice}
            else:
                self._applied_cache["voice"] = voice
            applied.append("voice")
        elif voice:
            unsupported.append("voice")
        for name in ("rate", "pitch", "volume"):
            value = request.get(name)
            if value is None:
                continue
            if name not in supported:
                unsupported.append(name)
                continue
            clamped = max(0, min(100, int(value)))
            if self._applied_cache.get(name) == clamped:
                applied.append(name)
                continue
            try:
                setattr(instance, name, clamped)
                self._applied_cache[name] = clamped
                applied.append(name)
            except Exception:
                unsupported.append(name)
        return applied, unsupported

    def speak(self, request):
        req_id = request.get("id")
        text = str(request.get("text") or "").strip()
        if not text:
            self._send("finished", id=req_id, duration=0.0, pcmBytes=0, pcmNonZero=False)
            return
        with self._state_lock:
            need_cancel = self.active_id is not None or self._draining
            self.active_id = None
            self._draining = False
        if need_cancel:
            # 绝不能在持有 _state_lock 时调用 instance.cancel()：
            # Vocalizer 等驱动的 cancel() 会 join 后台发声线程，而该线程会同步回调 _on_done/_on_index_reached
            # 尝试获取 _state_lock，导致 AB-BA 死锁、后续全部提词永久无声！
            try:
                self.instance.cancel()
            except Exception:
                pass
        with self._state_lock:
            self.active_id = req_id
            self._draining = True
            self._active_started = time.monotonic()
            self.runtime.ear_state.feed_bytes = 0
            self.runtime.ear_state.feed_nonzero = False
        try:
            applied, unsupported = self._apply_settings(request)
            self._send("started", id=req_id, applied=applied, unsupported=unsupported)
            if self.driver_name == "silence":
                with self._state_lock:
                    if self.active_id == req_id:
                        self.active_id = None
                    self._draining = False
                self._send("finished", id=req_id, duration=0.0, pcmBytes=0, pcmNonZero=False)
                return
            if self.driver_name == "sapi5":
                # SAPI5 末尾追加 500ms 静默，确保 SonicStream 与 WASAPI 完整输出句尾不截断。
                sequence = [
                    text,
                    self.runtime.commands.BreakCommand(500),
                    self.runtime.commands.IndexCommand(int(req_id)),
                ]
            else:
                sequence = [text, self.runtime.commands.IndexCommand(int(req_id))]
            self.instance.speak(sequence)
        except Exception as exc:
            with self._state_lock:
                if self.active_id == req_id:
                    self.active_id = None
                self._draining = False
            self._send("error", id=req_id, code="speak_failed", message=str(exc))

    def cancel(self, request):
        req_id = request.get("id")
        with self._state_lock:
            prev_id = self.active_id
            self.active_id = None
            self._draining = False
        try:
            # 即使 active_id 已为 None，仍必须调用 cancel() 清理硬件尾音缓冲。
            if self.instance is not None:
                self.instance.cancel()
        except Exception:
            pass
        self._send("cancelled", id=req_id if req_id is not None else prev_id)

    def terminate(self):
        if self.instance is not None:
            try:
                self.instance.cancel()
            except Exception:
                pass
            try:
                self.instance.terminate()
            except Exception:
                pass
            self.instance = None


def main() -> int:
    parser = argparse.ArgumentParser(description="Voice Prompter 2.0 NVDA Voice Host")
    parser.add_argument("--nvda-dir", required=True)
    parser.add_argument("--driver", required=True)
    parser.add_argument("--addons-dir", default="")
    parser.add_argument("--language", default="zh_CN")
    parser.add_argument("--output-device", default="default")
    parser.add_argument("--ear-channel", default="both", choices=("both", "left", "right"))
    parser.add_argument("--lib-dir", default="")
    args = parser.parse_args()

    for stream in (sys.stdin, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    protocol = ProtocolOutput()
    config_dir = tempfile.mkdtemp(prefix="vp2-voicehost-")
    runtime = Runtime(
        app_dir=args.nvda_dir,
        addons_dir=args.addons_dir,
        language=args.language,
        output_device=args.output_device,
        config_dir=config_dir,
        lib_dir=args.lib_dir,
        ear_channel=args.ear_channel,
        driver_name=args.driver,
    )
    host = None
    try:
        runtime.setup()
        host = VoiceHost(runtime, args.driver, protocol)
        host.start()
        host.serve()
        return 0
    except Exception as exc:
        protocol.send({"type": "error", "protocol": PROTOCOL, "id": None, "code": "startup_failed", "message": str(exc)})
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        if host is not None:
            try:
                host.terminate()
            except Exception:
                pass
        try:
            runtime.cleanup()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())
