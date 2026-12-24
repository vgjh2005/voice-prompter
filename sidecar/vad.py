"""人声活动检测（Adaptive NumPy VAD + 可选 Silero VAD v5 神经网络检测），兼顾清唱/演讲静音门控与强伴奏弹唱。

设计要点：
- `off`: 不做门控，全部音频均送入识别；
- `speech`: 严格能量 + 语音频段（220Hz~3800Hz）能量比门控，静音/呼吸声直接跳过；
- `adaptive`（零依赖保底，兼容弹唱）：纯 NumPy 实现，持续跟踪背景噪声/乐器底噪基线；
- `neural`（强伴奏/弹唱推荐）：复用已安装的 `sherpa-onnx` 加载 2.2 MB `silero_vad_v5.onnx`，
  精准分离人声与吉他/钢琴/鼓点前奏；若未安装 `sherpa-onnx` 或未下载模型，自动无缝回退到 `adaptive`。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


class AdaptiveVAD:
    def __init__(self, sample_rate: int = 16000, mode: str = "adaptive"):
        self.sample_rate = sample_rate
        self.mode = mode if mode in {"off", "speech", "adaptive"} else "adaptive"
        self.backend = "adaptive_numpy"
        self._noise_floor = 0.0018
        self._hangover_frames = 0

    def reset(self) -> None:
        self._noise_floor = 0.0018
        self._hangover_frames = 0

    def set_mode(self, mode: str) -> None:
        if mode in {"off", "speech", "adaptive"}:
            self.mode = mode

    def is_voice_active(self, pcm: np.ndarray) -> bool:
        """判断当前音频块/窗口是否包含值得送入 ASR 的人声活动（兼容专业低增益声卡如 RME Fireface）。"""
        if self.mode == "off":
            return True
        if pcm is None or pcm.size < 160:
            return False
        samples = np.asarray(pcm, dtype=np.float32)
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms < 0.0012:
            if self._hangover_frames > 0:
                self._hangover_frames -= 1
                return True
            self._noise_floor = self._noise_floor * 0.92 + rms * 0.08
            return False

        # 计算 220Hz~3800Hz 人声核心频段能量占比，抑制低频敲击/高频底噪。
        window = samples[-min(samples.size, 4096):]
        spec = np.abs(np.fft.rfft(window))
        freqs = np.fft.rfftfreq(window.size, d=1.0 / self.sample_rate)
        total_energy = float(np.sum(spec * spec)) + 1e-12
        vocal_mask = (freqs >= 220.0) & (freqs <= 3800.0)
        vocal_ratio = float(np.sum(spec[vocal_mask] ** 2)) / total_energy

        if self.mode == "speech":
            active = rms >= max(0.0032, self._noise_floor * 2.0) and vocal_ratio >= 0.35
        else:
            # adaptive（兼容弹唱伴奏与专业声卡低输入电平）
            threshold = max(0.0024, min(0.035, self._noise_floor * 1.75))
            active = rms >= threshold and vocal_ratio >= 0.25

        if active:
            self._hangover_frames = 2
            return True
        self._noise_floor = min(0.025, self._noise_floor * 0.90 + rms * 0.10)
        if self._hangover_frames > 0:
            self._hangover_frames -= 1
            return True
        return False


class NeuralVAD:
    """基于 sherpa-onnx Silero VAD v5 的轻量神经网络人声检测器（异常或缺失模型时自动回退 AdaptiveVAD）。"""

    def __init__(self, model_path: str | Path, sample_rate: int = 16000, threshold: float = 0.42):
        self.sample_rate = sample_rate
        self.mode = "neural"
        self.backend = "silero_onnx"
        self._fallback = AdaptiveVAD(sample_rate=sample_rate, mode="adaptive")
        self._window_size = 512
        self._hangover_frames = 0
        self._detector = None
        self._model_path = Path(model_path)
        self._init_detector(threshold)

    def _init_detector(self, threshold: float) -> None:
        if not self._model_path.is_file():
            self.backend = "adaptive_fallback"
            return
        try:
            import sherpa_onnx
            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = str(self._model_path)
            cfg.silero_vad.threshold = float(threshold)
            cfg.silero_vad.min_silence_duration = 0.25
            cfg.silero_vad.min_speech_duration = 0.12
            cfg.silero_vad.window_size = self._window_size
            cfg.sample_rate = self.sample_rate
            cfg.num_threads = 1
            cfg.debug = False
            self._detector = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=10)
        except Exception:
            self._detector = None
            self.backend = "adaptive_fallback"

    @property
    def using_neural(self) -> bool:
        return self._detector is not None

    def reset(self) -> None:
        self._hangover_frames = 0
        self._fallback.reset()
        if self._detector is not None:
            try:
                self._detector.reset()
            except Exception:
                pass

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        if mode in {"off", "speech", "adaptive"}:
            self._fallback.set_mode(mode)

    def is_voice_active(self, pcm: np.ndarray) -> bool:
        if self.mode == "off":
            return True
        if self.mode != "neural" or self._detector is None:
            return self._fallback.is_voice_active(pcm)
        if pcm is None or pcm.size < self._window_size:
            return False
        try:
            # 对低电平专业声卡先做温和归一化，确保轻声清唱也能被 Silero VAD v5 准确检出。
            samples = normalize_gain_for_asr(np.asarray(pcm, dtype=np.float32).reshape(-1))
            self._detector.reset()
            detected = False
            step = self._window_size
            for start in range(0, samples.size - step + 1, step):
                self._detector.accept_waveform(samples[start:start + step])
                if self._detector.is_speech_detected():
                    detected = True
            while not self._detector.empty():
                self._detector.pop()
                detected = True
            if detected:
                self._hangover_frames = 2
                return True
            if self._hangover_frames > 0:
                self._hangover_frames -= 1
                return True
            return False
        except Exception:
            return self._fallback.is_voice_active(pcm)


def resolve_neural_vad_model(model_dir: str | Path | None) -> Path | None:
    if not model_dir:
        return None
    root = Path(model_dir)
    for rel in ("vad_neural/silero_vad_v5.onnx", "vad_neural/silero_vad.onnx"):
        cand = root / rel
        if cand.is_file():
            return cand
    return None


def create_vad(sample_rate: int = 16000, mode: str = "adaptive", model_dir: str | Path | None = None):
    """创建 VAD 实例：mode='neural' 且模型+sherpa-onnx 就绪时返回 NeuralVAD，否则平滑回退 AdaptiveVAD。"""
    if mode == "neural":
        model_path = resolve_neural_vad_model(model_dir)
        if model_path is not None:
            vad = NeuralVAD(model_path, sample_rate=sample_rate)
            if vad.using_neural:
                return vad
        return AdaptiveVAD(sample_rate=sample_rate, mode="adaptive")
    return AdaptiveVAD(sample_rate=sample_rate, mode=mode)


def normalize_gain_for_asr(pcm: np.ndarray) -> np.ndarray:
    """对专业声卡低电平输入做安全峰值归一化（最大增益 30x），显著提升轻声说话/唱歌识别率。"""
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.size == 0:
        return arr
    peak = float(np.max(np.abs(arr)))
    if peak < 0.0012 or peak >= 0.35:
        return arr
    gain = min(30.0, 0.55 / peak)
    return np.clip(arr * gain, -0.98, 0.98).astype(np.float32)


def trim_leading_silence_for_streaming(pcm: np.ndarray, sample_rate: int = 16000, min_keep_seconds: float = 0.65) -> np.ndarray:
    """流式识别窗口裁剪前导长静音（保留 0.15s 前置气口），大幅缩短编码器有效音频长度、降低单次推理耗时。"""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    min_keep = int(sample_rate * min_keep_seconds)
    if arr.size <= min_keep:
        return arr
    frame_len = max(160, int(sample_rate * 0.05))
    n_frames = arr.size // frame_len
    if n_frames < 8:
        return arr
    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(np.max(rms))
    if peak_rms < 0.0015:
        return arr[-min_keep:]
    thr = max(0.0018, peak_rms * 0.14)
    active = np.where(rms >= thr)[0]
    if active.size == 0:
        return arr[-min_keep:]
    start_f = max(0, int(active[0]) - 3)  # 保留 150ms 前置气口防吃字
    trimmed = arr[start_f * frame_len:]
    if trimmed.size < min_keep:
        return arr[-min_keep:]
    return trimmed


def prepare_singing_clip_for_asr(pcm: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """听唱整段音频预处理：零相移 75Hz 高通去直流/喷麦 + 裁剪前后长静音 + 自动增益归一化。"""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    if arr.size < 320:
        return arr
    # 1. 零相移频域 75Hz 高通：彻底去掉直流偏置、50Hz 交流底噪与喷麦低频，同时 0dB 无损保留 80Hz 以上全部人声！
    arr = arr - float(np.mean(arr))
    spec = np.fft.rfft(arr)
    freqs = np.fft.rfftfreq(arr.size, d=1.0 / sample_rate)
    spec[freqs < 75.0] = 0.0
    arr = np.fft.irfft(spec, n=arr.size).astype(np.float32)

    # 2. 按 50ms 帧能量裁掉前后冗余静音（保留前 0.25s、后 0.30s，避免模型在 2 秒尾静音里幻听）
    frame_len = max(160, int(sample_rate * 0.05))
    n_frames = arr.size // frame_len
    if n_frames >= 6:
        frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(frames * frames, axis=1))
        peak_rms = float(np.max(rms))
        if peak_rms > 0.001:
            floor = float(np.percentile(rms, 20))
            thr = max(floor * 2.0, peak_rms * 0.12, 0.0012)
            active = np.where(rms >= thr)[0]
            if active.size > 0:
                start_f = max(0, int(active[0]) - 5)
                end_f = min(n_frames, int(active[-1]) + 7)
                arr = arr[start_f * frame_len: end_f * frame_len]

    return normalize_gain_for_asr(arr)
