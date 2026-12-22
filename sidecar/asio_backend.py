"""Windows 原生 ASIO COM 驱动枚举、单通道采集与控制面板调用（不含 ASIO SDK）。"""
from __future__ import annotations

import ctypes as c
import os
import queue
import threading
import uuid
from typing import Callable

import numpy as np

from .audio import AudioError, AudioRestartRequired, StreamingResampler
from .config import SAMPLE_RATE

if os.name == "nt":
    import winreg
else:
    winreg = None


class _GUID(c.Structure):
    _fields_ = [("data", c.c_ubyte * 16)]


class _ChannelInfo(c.Structure):
    _fields_ = [
        ("channel", c.c_long), ("isInput", c.c_long), ("isActive", c.c_long),
        ("channelGroup", c.c_long), ("type", c.c_long), ("name", c.c_char * 32),
    ]


class _BufferInfo(c.Structure):
    _fields_ = [("isInput", c.c_long), ("channelNum", c.c_long), ("buffers", c.c_void_p * 2)]


_BUFFER_SWITCH = c.WINFUNCTYPE(None, c.c_long, c.c_long) if os.name == "nt" else None
_RATE_CHANGED = c.WINFUNCTYPE(None, c.c_double) if os.name == "nt" else None
_MESSAGE = c.WINFUNCTYPE(c.c_long, c.c_long, c.c_long, c.c_void_p, c.c_void_p) if os.name == "nt" else None


class _Callbacks(c.Structure):
    _fields_ = [
        ("bufferSwitch", _BUFFER_SWITCH),
        ("sampleRateDidChange", _RATE_CHANGED),
        ("asioMessage", _MESSAGE),
        ("bufferSwitchTimeInfo", c.c_void_p),
    ]


def _decode_name(value) -> str:
    raw = bytes(value).split(b"\0", 1)[0]
    for enc in ("utf-8", "mbcs", "latin-1"):
        try:
            return raw.decode(enc).strip()
        except Exception:
            pass
    return raw.decode("latin-1", errors="replace").strip()


def _registered_drivers() -> list[dict]:
    if winreg is None:
        return []
    drivers = []
    try:
        root = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\ASIO", 0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY)
    except OSError:
        return []
    with root:
        idx = 0
        while True:
            try:
                key_name = winreg.EnumKey(root, idx)
                idx += 1
            except OSError:
                break
            try:
                with winreg.OpenKey(root, key_name) as key:
                    clsid = winreg.QueryValueEx(key, "CLSID")[0]
                    try:
                        desc = winreg.QueryValueEx(key, "Description")[0]
                    except OSError:
                        desc = ""
                drivers.append({"name": desc or key_name, "clsid": clsid})
            except OSError:
                continue
    return drivers


class _ASIODriver:
    def __init__(self, clsid: str):
        self._object = c.c_void_p()
        self._com_needs_uninit = False
        self._com_thread_id = threading.get_ident()
        self._buffers_created = False
        self._started = False
        hr = c.windll.ole32.CoInitializeEx(None, 0x2)
        if hr < 0 and hr != -2147417850:
            raise AudioError(f"ASIO COM 初始化失败：0x{hr & 0xFFFFFFFF:08X}")
        self._com_needs_uninit = hr >= 0
        try:
            guid = _GUID.from_buffer_copy(uuid.UUID(clsid).bytes_le)
            ole = c.windll.ole32
            ole.CoCreateInstance.argtypes = [c.c_void_p, c.c_void_p, c.c_ulong, c.c_void_p, c.POINTER(c.c_void_p)]
            hr = ole.CoCreateInstance(c.byref(guid), None, 0x1, c.byref(guid), c.byref(self._object))
            if hr < 0:
                raise AudioError(f"创建 ASIO 驱动失败：0x{hr & 0xFFFFFFFF:08X}")
            vtable_addr = c.cast(self._object.value, c.POINTER(c.c_void_p)).contents.value
            self._vtable = (c.c_void_p * 32).from_address(vtable_addr)
            user32 = c.windll.user32
            user32.GetDesktopWindow.restype = c.c_void_p
            ok = c.WINFUNCTYPE(c.c_long, c.c_void_p, c.c_void_p)(self._vtable[3])(self._object, user32.GetDesktopWindow())
            if not ok:
                raise AudioError("ASIO 驱动初始化失败，可能已被其他程序独占")
        except Exception:
            self.close()
            raise

    def _check(self, result: int, action: str) -> None:
        if result:
            raise AudioError(f"{action}失败（ASIO 错误码 {result}）")

    def channel_count(self) -> int:
        inputs, outputs = c.c_long(), c.c_long()
        fn = c.WINFUNCTYPE(c.c_long, c.c_void_p, c.POINTER(c.c_long), c.POINTER(c.c_long))(self._vtable[9])
        self._check(fn(self._object, c.byref(inputs), c.byref(outputs)), "读取 ASIO 通道数")
        return int(inputs.value)

    def channel_info(self, ch: int) -> _ChannelInfo:
        info = _ChannelInfo(channel=ch, isInput=1)
        fn = c.WINFUNCTYPE(c.c_long, c.c_void_p, c.POINTER(_ChannelInfo))(self._vtable[18])
        self._check(fn(self._object, c.byref(info)), f"读取 ASIO 通道 {ch + 1}")
        return info

    def sample_rate(self) -> float:
        rate = c.c_double()
        fn = c.WINFUNCTYPE(c.c_long, c.c_void_p, c.POINTER(c.c_double))(self._vtable[13])
        self._check(fn(self._object, c.byref(rate)), "读取 ASIO 采样率")
        return float(rate.value)

    def buffer_size(self) -> int:
        vals = [c.c_long() for _ in range(4)]
        fn = c.WINFUNCTYPE(
            c.c_long, c.c_void_p, c.POINTER(c.c_long), c.POINTER(c.c_long), c.POINTER(c.c_long), c.POINTER(c.c_long),
        )(self._vtable[11])
        self._check(fn(self._object, *(c.byref(v) for v in vals)), "读取 ASIO 缓冲区")
        lo, hi, pref, _ = (v.value for v in vals)
        return pref if pref > 0 else (hi if hi > 0 else max(256, lo))

    def create_input_buffers(self, buf_info, buf_size: int, callbacks) -> None:
        fn = c.WINFUNCTYPE(
            c.c_long, c.c_void_p, c.POINTER(_BufferInfo), c.c_long, c.c_long, c.POINTER(_Callbacks),
        )(self._vtable[19])
        self._check(fn(self._object, c.byref(buf_info), 1, buf_size, c.byref(callbacks)), "创建 ASIO 缓冲区")
        self._buffers_created = True

    def start(self) -> None:
        fn = c.WINFUNCTYPE(c.c_long, c.c_void_p)(self._vtable[7])
        self._check(fn(self._object), "启动 ASIO 采集")
        self._started = True

    def control_panel(self) -> None:
        fn = c.WINFUNCTYPE(c.c_long, c.c_void_p)(self._vtable[21])
        self._check(fn(self._object), "打开 ASIO 控制面板")

    def close(self) -> None:
        if self._object.value:
            try:
                if self._started:
                    c.WINFUNCTYPE(c.c_long, c.c_void_p)(self._vtable[8])(self._object)
                    self._started = False
                if self._buffers_created:
                    c.WINFUNCTYPE(c.c_long, c.c_void_p)(self._vtable[20])(self._object)
                    self._buffers_created = False
            finally:
                c.WINFUNCTYPE(c.c_ulong, c.c_void_p)(self._vtable[2])(self._object)
                self._object = c.c_void_p()
        if self._com_needs_uninit and self._com_thread_id == threading.get_ident():
            c.windll.ole32.CoUninitialize()
            self._com_needs_uninit = False


def _convert_asio_samples(address: int, count: int, sample_type: int) -> np.ndarray:
    if not address or count <= 0:
        return np.zeros(0, dtype=np.float32)
    # 常见 LSB ASIO 样本类型：16=Int16LSB, 17=Int24LSB, 18=Int32LSB, 19=Float32LSB, 20=Float64LSB
    if sample_type == 16:
        raw = np.ctypeslib.as_array((c.c_int16 * count).from_address(address))
        return (raw.astype(np.float32) / 32768.0).copy()
    if sample_type == 17:
        raw = np.ctypeslib.as_array((c.c_uint8 * (count * 3)).from_address(address)).reshape(count, 3)
        ints = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
        ints = np.where(ints & 0x800000, ints - 0x1000000, ints)
        return (ints.astype(np.float32) / 8388608.0).copy()
    if sample_type == 18:
        raw = np.ctypeslib.as_array((c.c_int32 * count).from_address(address))
        return (raw.astype(np.float32) / 2147483648.0).copy()
    if sample_type == 19:
        raw = np.ctypeslib.as_array((c.c_float * count).from_address(address))
        return raw.astype(np.float32).copy()
    if sample_type == 20:
        raw = np.ctypeslib.as_array((c.c_double * count).from_address(address))
        return raw.astype(np.float32).copy()
    # 默认按 Int32 处理
    raw = np.ctypeslib.as_array((c.c_int32 * count).from_address(address))
    return (raw.astype(np.float32) / 2147483648.0).copy()


def list_asio_drivers() -> list[dict]:
    registered = _registered_drivers()
    drivers = []
    for info in registered:
        drv = None
        channels = []
        sample_rate = 0.0
        error = ""
        try:
            drv = _ASIODriver(info["clsid"])
            count = drv.channel_count()
            sample_rate = drv.sample_rate()
            for ch in range(count):
                ch_info = drv.channel_info(ch)
                channels.append({
                    "index": ch,
                    "name": _decode_name(ch_info.name) or f"输入通道 {ch + 1}",
                })
        except Exception as exc:
            error = str(exc)
        finally:
            if drv is not None:
                drv.close()
        drivers.append({
            "id": info["clsid"],
            "name": info["name"],
            "displayName": info["name"],
            "backend": "asio",
            "sampleRate": sample_rate,
            "channels": channels,
            "channelCount": len(channels),
            "available": not error,
            "error": error,
        })
    return drivers


def open_asio_control_panel(device_id: str) -> str:
    registered = _registered_drivers()
    match = next((d for d in registered if d["clsid"] == device_id or d["name"] == device_id), None)
    if match is None:
        raise AudioError("未找到对应的 ASIO 驱动")
    drv = _ASIODriver(match["clsid"])
    try:
        drv.control_panel()
        return f"已打开 {match['name']} 控制面板"
    finally:
        drv.close()


class AsioCaptureStream:
    """在专用 STA COM 线程中运行 ASIO 单通道采集流。"""

    def __init__(self, device_id: str, channel: int = 0, on_chunk: Callable[[np.ndarray], None] | None = None):
        self._device_id = device_id
        self._channel = max(0, int(channel))
        self._on_chunk = on_chunk
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="VoicePrompterASIO", daemon=True)
        self._thread.start()
        self._ready_event.wait(timeout=8.0)
        if self._error is not None:
            raise self._error

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        registered = _registered_drivers()
        match = next((d for d in registered if d["clsid"] == self._device_id or d["name"] == self._device_id), None)
        if match is None and registered:
            match = registered[0]
        if match is None:
            self._error = AudioError("系统未安装可用的 ASIO 驱动")
            self._ready_event.set()
            return
        drv = None
        try:
            drv = _ASIODriver(match["clsid"])
            count = drv.channel_count()
            if self._channel >= count:
                raise AudioError(f"ASIO 通道 {self._channel + 1} 超出范围（共 {count} 个输入通道）")
            ch_info = drv.channel_info(self._channel)
            rate = drv.sample_rate()
            buf_size = drv.buffer_size()
            resampler = StreamingResampler(rate, SAMPLE_RATE)
            buf_info = _BufferInfo(isInput=1, channelNum=self._channel)

            def on_switch(double_buf_idx, _direct):
                if self._stop_event.is_set():
                    return
                addr = buf_info.buffers[int(double_buf_idx) & 1]
                pcm = _convert_asio_samples(addr, buf_size, ch_info.type)
                resampled = resampler.process(pcm)
                if resampled.size and self._on_chunk:
                    self._on_chunk(resampled)

            def on_rate_changed(_new_rate):
                self._stop_event.set()

            def on_message(selector, value, _msg, _opt):
                # kAsioSelectorSupported=1, kAsioEngineVersion=2, kAsioResetRequest=3, kAsioSupportsTimeInfo=7
                if selector == 1:
                    return 1 if value in {1, 2, 3} else 0
                if selector == 2:
                    return 2
                if selector == 3:
                    self._stop_event.set()
                    return 1
                return 0

            cb_switch = _BUFFER_SWITCH(on_switch)
            cb_rate = _RATE_CHANGED(on_rate_changed)
            cb_msg = _MESSAGE(on_message)
            callbacks = _Callbacks(bufferSwitch=cb_switch, sampleRateDidChange=cb_rate, asioMessage=cb_msg, bufferSwitchTimeInfo=None)
            drv.create_input_buffers(buf_info, buf_size, callbacks)
            drv.start()
            self._ready_event.set()
            while not self._stop_event.is_set():
                self._stop_event.wait(0.1)
        except Exception as exc:
            self._error = exc
            self._ready_event.set()
        finally:
            if drv is not None:
                drv.close()
