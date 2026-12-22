"""本地 ASR 引擎封装（SenseVoiceSmall ONNX + Qwen3-ASR）与滚动窗口增量去重。"""
from __future__ import annotations

import gc
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

WARMUP_SECONDS = 0.45

# 常见静音/气口幻听短词过滤表（防止无人声时误触跳句）
_HALLUCINATION_SET = {
    "嗯", "啊", "哦", "呃", "唉", "哼", "嘿", "喂", "谢谢", "感谢观看",
    "请订阅", "字幕由", "music", "applause", "laughter",
}


@dataclass
class RecognitionResult:
    text: str
    language: str


def normalize_language(value: str, forced: str = "auto") -> str:
    if forced in {"zh", "yue"}:
        return forced
    value = (value or "").lower()
    if "cantonese" in value or "yue" in value or "粤语" in value:
        return "yue"
    if "chinese" in value or "mandarin" in value or re.search(r"(?:^|[^a-z])zh(?:[^a-z]|$)", value):
        return "zh"
    return "unknown"


def clean_text(value: str) -> str:
    value = re.sub(r"<\|[^|]*\|>", "", value or "")
    value = re.sub(r"<\|[^>]*>", "", value or "")
    return re.sub(r"\s+", " ", value).strip()


def filter_hallucination(text: str) -> str:
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    stripped = re.sub(r"[^\w\u4e00-\u9fff]+", "", cleaned).lower()
    if stripped in _HALLUCINATION_SET:
        return ""
    return cleaned


class SenseVoiceASR:
    def __init__(self, directory: Path, threads: int = 4):
        import sherpa_onnx
        self._lock = threading.Lock()
        self._closed = False
        self._recognizer = None
        self._threads = threads
        self._directory = directory
        self._sherpa = sherpa_onnx
        self._language = "auto"
        self.device = "cpu"
        self._load()

    def _load(self):
        if self._closed:
            raise RuntimeError("识别引擎已关闭")
        if self._recognizer is None:
            self._recognizer = self._sherpa.OfflineRecognizer.from_sense_voice(
                model=str(self._directory / "model.int8.onnx"),
                tokens=str(self._directory / "tokens.txt"),
                num_threads=self._threads,
                sample_rate=16000,
                language=self._language,
                use_itn=True,
                debug=False,
            )

    def transcribe(self, samples, language: str = "auto") -> RecognitionResult:
        import numpy as np
        requested = language if language in {"auto", "zh", "yue"} else "auto"
        with self._lock:
            if self._closed:
                return RecognitionResult("", "unknown")
            self._language = requested
            self._load()
            stream = self._recognizer.create_stream()
            stream.set_option("language", requested)
            stream.accept_waveform(16000, np.asarray(samples, dtype=np.float32))
            self._recognizer.decode_stream(stream)
            result = stream.result
        text = result.get("text", "") if isinstance(result, dict) else getattr(result, "text", "")
        detected = result.get("lang", "") if isinstance(result, dict) else getattr(result, "lang", "")
        return RecognitionResult(filter_hallucination(text), normalize_language(str(detected), language))

    def warmup(self):
        import numpy as np
        self.transcribe(np.zeros(int(16000 * WARMUP_SECONDS), dtype="float32"), "auto")

    def close(self):
        with self._lock:
            self._closed = True
            self._recognizer = None


class QwenASR:
    def __init__(self, directory: Path, tier: str):
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        try:
            import numpy  # noqa: F401  # 防止 Windows 上 torch._C 嵌套导入 numpy._core._multiarray_umath 死锁
        except ImportError:
            pass
        import torch
        from qwen_asr import Qwen3ASRModel
        self._lock = threading.Lock()
        self._closed = False
        use_cuda = bool(torch.cuda.is_available())
        if use_cuda:
            # 实测 GTX 1070 (8GB) 上 Qwen3-ASR-1.7B 用 float32 需 ~7.6GB 显存会 OOM/meta 崩溃，
            # 而 float16 仅占 3.81GB（0.6B 仅 1.47GB）且单次推理仅 0.44 秒，统一使用 float16 最稳最快。
            try:
                self._model = Qwen3ASRModel.from_pretrained(
                    str(directory), dtype=torch.float16, device_map="cuda:0",
                    local_files_only=True, max_inference_batch_size=1, max_new_tokens=128,
                )
                self.device = "cuda"
            except Exception as error:
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                # 显存不足或 CUDA 加载异常时，安全回退到 CPU float32，避免直接报错不可用。
                self._model = Qwen3ASRModel.from_pretrained(
                    str(directory), dtype=torch.float32, device_map="cpu",
                    local_files_only=True, max_inference_batch_size=1, max_new_tokens=128,
                )
                self.device = "cpu"
        else:
            self._model = Qwen3ASRModel.from_pretrained(
                str(directory), dtype=torch.float32, device_map="cpu",
                local_files_only=True, max_inference_batch_size=1, max_new_tokens=128,
            )
            self.device = "cpu"
        self._tier = tier

    def transcribe(self, samples, language: str = "auto") -> RecognitionResult:
        import numpy as np
        language_name = {"zh": "Chinese", "yue": "Cantonese"}.get(language)
        with self._lock:
            if self._closed or self._model is None:
                return RecognitionResult("", "unknown")
            results = self._model.transcribe(audio=(np.asarray(samples, dtype=np.float32), 16000), language=language_name)
        if not results:
            return RecognitionResult("", "unknown")
        first = results[0]
        return RecognitionResult(filter_hallucination(first.text), normalize_language(first.language, language))

    def warmup(self):
        import numpy as np
        self.transcribe(np.zeros(int(16000 * WARMUP_SECONDS), dtype="float32"), "auto")

    def close(self):
        with self._lock:
            self._closed = True
            self._model = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


class FireRedASR:
    """FireRedASR-AED-L int8（sherpa-onnx 原生推理，中文/带伴奏演唱字准率极高且免装 PyTorch）。"""

    def __init__(self, directory: Path, threads: int = 4):
        import sherpa_onnx
        self._lock = threading.Lock()
        self._closed = False
        self._directory = directory
        self._threads = threads
        self._sherpa = sherpa_onnx
        self.device = "cpu"
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_fire_red_asr(
            encoder=str(directory / "encoder.int8.onnx"),
            decoder=str(directory / "decoder.int8.onnx"),
            tokens=str(directory / "tokens.txt"),
            num_threads=threads,
            debug=False,
        )

    def transcribe(self, samples, language: str = "auto") -> RecognitionResult:
        import numpy as np
        with self._lock:
            if self._closed or self._recognizer is None:
                return RecognitionResult("", "unknown")
            stream = self._recognizer.create_stream()
            stream.accept_waveform(16000, np.asarray(samples, dtype=np.float32))
            self._recognizer.decode_stream(stream)
            text = filter_hallucination(getattr(stream.result, "text", ""))
        return RecognitionResult(text, normalize_language("zh", language))

    def warmup(self):
        import numpy as np
        self.transcribe(np.zeros(int(16000 * WARMUP_SECONDS), dtype="float32"), "auto")

    def close(self):
        with self._lock:
            self._closed = True
            self._recognizer = None


class FasterWhisperASR:
    """Faster-Whisper Large-v3-Turbo（CTranslate2 引擎，擅长英日韩与中英混唱，自动 CUDA/CPU 回退）。"""

    def __init__(self, directory: Path, threads: int = 4):
        from faster_whisper import WhisperModel
        self._lock = threading.Lock()
        self._closed = False
        try:
            self._model = WhisperModel(
                str(directory), device="cuda", compute_type="float16", local_files_only=True,
            )
            self.device = "cuda"
        except Exception:
            self._model = WhisperModel(
                str(directory), device="cpu", compute_type="int8", cpu_threads=threads, local_files_only=True,
            )
            self.device = "cpu"

    def transcribe(self, samples, language: str = "auto") -> RecognitionResult:
        import numpy as np
        lang_arg = {"zh": "zh", "yue": "yue"}.get(language)
        with self._lock:
            if self._closed or self._model is None:
                return RecognitionResult("", "unknown")
            segments, info = self._model.transcribe(
                np.asarray(samples, dtype=np.float32),
                language=lang_arg,
                beam_size=1,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = filter_hallucination("".join(seg.text for seg in segments))
            det_lang = getattr(info, "language", "") or ""
        return RecognitionResult(text, normalize_language(det_lang, language))

    def warmup(self):
        import numpy as np
        self.transcribe(np.zeros(int(16000 * WARMUP_SECONDS), dtype="float32"), "auto")

    def close(self):
        with self._lock:
            self._closed = True
            self._model = None
        gc.collect()


def create_asr(tier: str, directory: Path, threads: int = 4):
    if tier == "low":
        return SenseVoiceASR(directory, threads)
    if tier == "firered":
        return FireRedASR(directory, threads)
    if tier == "whisper":
        return FasterWhisperASR(directory, threads)
    if tier in {"medium", "high"}:
        return QwenASR(directory, tier)
    raise ValueError(f"不支持的识别档位：{tier}")


class TextDeduplicator:
    """滚动窗口重叠边界去重。"""

    def __init__(self):
        self._tail = ""

    def reset(self):
        self._tail = ""

    def merge(self, text: str) -> str:
        text = clean_text(text)
        if not text:
            return ""
        if not self._tail:
            new = text
        else:
            max_overlap = min(len(self._tail), len(text), 160)
            overlap = 0
            for size in range(max_overlap, 0, -1):
                if self._tail[-size:] == text[:size]:
                    overlap = size
                    break
            new = text[overlap:]
        if not new:
            return ""
        self._tail = (self._tail + new)[-240:]
        return new
