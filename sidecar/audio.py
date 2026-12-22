"""统一音频采集与设备枚举（WASAPI + ASIO），自动重采样至 16kHz 单声道 float32。"""
from __future__ import annotations

import queue
import threading
from typing import Callable

import numpy as np

from .config import SAMPLE_RATE


class AudioError(RuntimeError):
    """音频设备打开或采集失败。"""


class AudioRestartRequired(AudioError):
    """ASIO 采样率或缓冲区变更需要重建采集流。"""


class StreamingResampler:
    """将任意设备采样率转换为 16kHz 单声道 float32。"""

    def __init__(self, source_rate: float, target_rate: int = SAMPLE_RATE):
        self.source_rate = float(source_rate or target_rate)
        self.target_rate = int(target_rate)
        self._soxr = None
        if abs(self.source_rate - self.target_rate) > 1.0:
            try:
                import soxr
                self._soxr = soxr.ResampleStream(self.source_rate, self.target_rate, 1, dtype="float32", quality="HQ")
            except Exception:
                self._soxr = None

    def process(self, mono: np.ndarray) -> np.ndarray:
        arr = np.asarray(mono, dtype=np.float32).reshape(-1)
        if arr.size == 0 or abs(self.source_rate - self.target_rate) <= 1.0:
            return arr
        if self._soxr is not None:
            return np.asarray(self._soxr.resample_chunk(arr, last=False), dtype=np.float32)
        ratio = self.target_rate / self.source_rate
        out_len = max(1, int(round(arr.size * ratio)))
        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, out_len, endpoint=False)
        return np.interp(x_new, x_old, arr).astype(np.float32)


def list_wasapi_devices() -> list[dict]:
    import sounddevice as sd
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    wasapi_api = next((idx for idx, api in enumerate(hostapis) if "wasapi" in str(api.get("name", "")).lower()), None)
    if wasapi_api is not None:
        default_in = int(hostapis[wasapi_api].get("default_input_device", -1))
    else:
        default_in = sd.default.device[0] if isinstance(sd.default.device, (tuple, list)) else -1
    results = []
    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        if wasapi_api is not None and dev.get("hostapi") != wasapi_api:
            continue
        name = str(dev.get("name", f"设备 {idx}")).strip()
        results.append({
            "id": name,
            "index": idx,
            "name": name,
            "displayName": name + ("（系统默认）" if idx == default_in else ""),
            "backend": "wasapi",
            "channels": int(dev.get("max_input_channels", 1)),
            "sampleRate": float(dev.get("default_samplerate", SAMPLE_RATE)),
            "isDefault": idx == default_in,
        })
    if not results:
        fallback_default = sd.default.device[0] if isinstance(sd.default.device, (tuple, list)) else -1
        for idx, dev in enumerate(devices):
            if int(dev.get("max_input_channels", 0)) <= 0:
                continue
            name = str(dev.get("name", f"设备 {idx}")).strip()
            results.append({
                "id": name, "index": idx, "name": name, "displayName": name,
                "backend": "wasapi", "channels": int(dev.get("max_input_channels", 1)),
                "sampleRate": float(dev.get("default_samplerate", SAMPLE_RATE)),
                "isDefault": idx == fallback_default,
            })
    return results


def list_devices(backend: str = "wasapi") -> list[dict]:
    if backend == "asio":
        from .asio_backend import list_asio_drivers
        return list_asio_drivers()
    return list_wasapi_devices()


def list_output_devices() -> list[dict]:
    """列出系统可用的音频输出设备，供设置中独立指定提词耳返声卡。"""
    import sounddevice as sd
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    wasapi_api = next((idx for idx, api in enumerate(hostapis) if "wasapi" in str(api.get("name", "")).lower()), None)
    results = [{"id": "default", "name": "跟随 NVDA 默认输出设备"}]
    seen = set()
    for idx, dev in enumerate(devices):
        if int(dev.get("max_output_channels", 0)) <= 0:
            continue
        if wasapi_api is not None and dev.get("hostapi") != wasapi_api:
            continue
        name = str(dev.get("name", "")).strip()
        if name and name not in seen:
            seen.add(name)
            results.append({"id": name, "name": name})
    return results


class WasapiCaptureStream:
    """基于 sounddevice 的非阻塞 WASAPI 输入采集流。"""

    def __init__(
        self,
        device_name: str = "",
        on_chunk: Callable[[np.ndarray], None] | None = None,
    ):
        self._device_name = (device_name or "").strip()
        self._on_chunk = on_chunk
        self._stream = None
        self._resampler: StreamingResampler | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._stop = threading.Event()

    def _try_open_attempts(self, sd) -> tuple[object, float]:
        """按兼容优先级尝试打开 WASAPI / DirectSound / MME 输入流（自动兼容双声道与任意采样率）。"""
        devices = list_wasapi_devices()
        chosen = None
        if self._device_name:
            for item in devices:
                if item["name"] == self._device_name or item["id"] == self._device_name:
                    chosen = item
                    break
        if chosen is None and devices:
            chosen = next((item for item in devices if item.get("isDefault")), devices[0])

        # 构建候选尝试序列：(device_idx, channels, samplerate)
        attempts: list[tuple[int | None, int, float | None]] = []
        if chosen is not None:
            idx = int(chosen["index"])
            max_ch = max(1, min(2, int(chosen.get("channels", 1))))
            sr = float(chosen.get("sampleRate") or SAMPLE_RATE)
            attempts.append((idx, 1, sr))
            if max_ch > 1:
                attempts.append((idx, max_ch, sr))
            attempts.append((idx, 1, None))
            if max_ch > 1:
                attempts.append((idx, max_ch, None))

            # 若 WASAPI 独占或格式受限，自动寻找同名设备的 DirectSound / MME 共享通道兜底。
            all_devs = sd.query_devices()
            hostapis = sd.query_hostapis()
            target_name = chosen["name"]
            for d_idx, dev in enumerate(all_devs):
                if d_idx == idx or int(dev.get("max_input_channels", 0)) <= 0:
                    continue
                ha_name = str(hostapis[dev["hostapi"]].get("name", "")).lower()
                if ("directsound" in ha_name or "mme" in ha_name) and str(dev.get("name", "")).strip() == target_name:
                    d_ch = max(1, min(2, int(dev.get("max_input_channels", 1))))
                    attempts.append((d_idx, 1, None))
                    if d_ch > 1:
                        attempts.append((d_idx, d_ch, None))

        # 最后兜底：让 PortAudio 自动选择系统默认输入设备。
        attempts.append((None, 1, None))
        attempts.append((None, 2, None))

        def callback(indata, frames, time_info, status):
            if self._stop.is_set():
                return
            mono = np.mean(indata, axis=1, dtype=np.float32) if indata.ndim > 1 else indata.astype(np.float32).reshape(-1)
            resampled = self._resampler.process(mono) if self._resampler else mono
            if resampled.size == 0:
                return
            if self._on_chunk:
                self._on_chunk(resampled)
            else:
                try:
                    self._queue.put_nowait(resampled)
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        self._queue.put_nowait(resampled)
                    except queue.Empty:
                        pass

        seen = set()
        last_error: Exception | None = None
        for dev_idx, ch, sr in attempts:
            key = (dev_idx, ch, sr)
            if key in seen:
                continue
            seen.add(key)
            stream = None
            try:
                stream = sd.InputStream(
                    device=dev_idx,
                    channels=ch,
                    samplerate=sr,
                    dtype="float32",
                    blocksize=0,
                    callback=callback,
                )
                actual_sr = float(getattr(stream, "samplerate", sr or SAMPLE_RATE) or SAMPLE_RATE)
                self._resampler = StreamingResampler(actual_sr, SAMPLE_RATE)
                stream.start()
                return stream, actual_sr
            except Exception as err:
                last_error = err
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        raise AudioError(f"无法打开麦克风采集流：{last_error}")

    def start(self) -> None:
        import sounddevice as sd
        try:
            self._stream, _sr = self._try_open_attempts(sd)
            return
        except AudioError:
            # 常见于热插拔声卡/蓝牙耳机或切换采样率后 PortAudio 缓存过期：重建 PortAudio 设备表后重试一次。
            try:
                sd._terminate()
                sd._initialize()
            except Exception:
                pass
            try:
                self._stream, _sr = self._try_open_attempts(sd)
                return
            except AudioError as second_err:
                msg = str(second_err)
                if "-9999" in msg or "access" in msg.lower() or "denied" in msg.lower():
                    msg += "（请检查 Windows“设置 -> 隐私 -> 麦克风”是否允许桌面应用访问麦克风，或在插件设置中切换音频接口/设备）"
                raise AudioError(msg) from second_err

    def read(self, timeout: float = 0.2) -> np.ndarray | None:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass


def open_capture_stream(
    backend: str = "wasapi",
    device: str = "",
    asio_channel: int = 0,
    on_chunk: Callable[[np.ndarray], None] | None = None,
):
    if backend == "asio":
        import time
        from .asio_backend import AsioCaptureStream
        last_err = None
        for attempt in range(2):
            stream = AsioCaptureStream(device, channel=int(asio_channel), on_chunk=on_chunk)
            try:
                stream.start()
                return stream
            except Exception as err:
                last_err = err
                if attempt == 0:
                    time.sleep(0.18)
        raise AudioError(str(last_err))
    stream = WasapiCaptureStream(device_name=device, on_chunk=on_chunk)
    stream.start()
    return stream
