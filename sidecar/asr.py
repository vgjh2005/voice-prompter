"""本地 ASR 引擎封装（SenseVoiceSmall ONNX + FireRedASR-AED-L ONNX + Qwen3-ASR）与滚动窗口增量去重。"""
from __future__ import annotations

import gc
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path

WARMUP_SECONDS = 0.45
MAX_FIRERED_SECONDS = 55.0

# 常见静音/气口幻听短词过滤表（防止无人声时误触跳句）
_HALLUCINATION_SET = {
    "嗯", "啊", "哦", "呃", "唉", "哼", "嘿", "喂", "谢谢", "感谢观看",
    "请订阅", "字幕由", "music", "applause", "laughter",
}

NON_SPEECH_EVENTS = frozenset({
    "bgm", "music", "applause", "laughter", "crying", "cough", "sneeze", "cry",
})
_TAG_RE = re.compile(r"<\|([^|>]+)\|?>")


def default_cpu_threads(requested: int | None = None) -> int:
    """按本机 CPU 核心自动计算 ONNX 推理线程数（避免低核过载或高核闲置）。"""
    if requested is not None and int(requested) > 0:
        return max(1, min(16, int(requested)))
    cores = os.cpu_count() or 4
    return max(2, min(8, cores // 2))


@dataclass
class RecognitionResult:
    text: str
    language: str
    event: str = ""
    emotion: str = ""


def parse_sensevoice_event(raw_event: str = "", raw_text: str = "") -> str:
    """从 SenseVoice 输出字段或内嵌 `<|BGM|>` / `<|Applause|>` 等富文本标签提取音频事件。"""
    candidates = []
    if raw_event:
        candidates.append(str(raw_event))
    if raw_text:
        candidates.extend(_TAG_RE.findall(str(raw_text)))
    for token in candidates:
        cleaned = re.sub(r"[<|>]", "", str(token or "")).strip().lower()
        if not cleaned or cleaned in {"event_unknown", "emo_unknown", "woitn", "withitn", "nospeech"}:
            if cleaned == "nospeech":
                return "bgm"
            continue
        if cleaned in NON_SPEECH_EVENTS:
            return cleaned
        if cleaned == "speech":
            return "speech"
    return ""


def parse_sensevoice_emotion(raw_emotion: str = "", raw_text: str = "") -> str:
    """提取 SenseVoice 情感标签（happy / sad / angry / neutral 等）。"""
    emotions = {"happy", "sad", "angry", "neutral", "fearful", "disgusted", "surprised"}
    candidates = [str(raw_emotion or "")]
    if raw_text:
        candidates.extend(_TAG_RE.findall(str(raw_text)))
    for token in candidates:
        cleaned = re.sub(r"[<|>]", "", str(token or "")).strip().lower()
        if cleaned in emotions:
            return cleaned
    return ""


def is_non_speech_hallucination(result: RecognitionResult) -> bool:
    """判定是否为纯伴奏/掌声/笑声等非人声事件引发的短幻听（长歌词绝不误拦截）。"""
    ev = (result.event or "").strip().lower()
    if ev not in NON_SPEECH_EVENTS:
        return False
    stripped = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", "", result.text or "").lower()
    if not stripped:
        return True
    if stripped in _HALLUCINATION_SET:
        return True
    # 非人声事件伴随 <= 3 字符的零碎噪音视为误触；正常演唱歌词（>= 4 字符）照常放行。
    return len(stripped) <= 3


_ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def normalize_language(value: str, forced: str = "auto", profiles: dict[str, dict] | None = None) -> str:
    if forced and forced != "auto":
        return forced
    val = (value or "").strip().lower()
    if not val:
        return "unknown"
    if profiles:
        for code, prof in profiles.items():
            aliases = prof.get("detectedAliases") or ()
            for alias in aliases:
                a = str(alias).strip().lower()
                if not a:
                    continue
                if len(a) <= 3:
                    if re.search(rf"(?:^|[^a-z]){re.escape(a)}(?:[^a-z]|$)", val):
                        return code
                elif a in val:
                    return code
    if "cantonese" in val or "yue" in val or "粤语" in val:
        return "yue"
    if "chinese" in val or "mandarin" in val or re.search(r"(?:^|[^a-z])zh(?:[^a-z]|$)", val):
        return "zh"
    if "english" in val or re.search(r"(?:^|[^a-z])en(?:[^a-z]|$)", val):
        return "en"
    if "japanese" in val or re.search(r"(?:^|[^a-z])ja(?:[^a-z]|$)", val):
        return "ja"
    if "korean" in val or re.search(r"(?:^|[^a-z])ko(?:[^a-z]|$)", val):
        return "ko"
    return "unknown"


def clean_text(value: str) -> str:
    value = re.sub(r"<\|[^|]*\|>", "", value or "")
    value = re.sub(r"<\|[^>]*>", "", value or "")
    return re.sub(r"\s+", " ", value).strip()


def filter_hallucination(text: str) -> str:
    cleaned = clean_text(text)
    if not cleaned:
        return ""
    stripped = re.sub(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+", "", cleaned).lower()
    if stripped in _HALLUCINATION_SET:
        return ""
    return cleaned


class SenseVoiceASR:
    def __init__(self, directory: Path, threads: int | None = None):
        import sherpa_onnx
        self._lock = threading.Lock()
        self._closed = False
        self._recognizer = None
        self._threads = default_cpu_threads(threads)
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

    def transcribe(
        self,
        samples,
        language: str = "auto",
        context: str = "",
        language_profiles: dict[str, dict] | None = None,
    ) -> RecognitionResult:
        import numpy as np
        prof = (language_profiles or {}).get(language) or {}
        sv_lang = str(prof.get("sensevoice") or language or "auto").strip().lower()
        requested = sv_lang if sv_lang in {"auto", "zh", "yue", "en", "ja", "ko"} else "auto"
        # 国语/粤语默认允许混英语：当上下文中出现英文单词且允许混英时，用 auto 避免把英文强行音译成汉字！
        allow_en = bool(prof.get("allowEnglishMixing", language in {"zh", "yue", "auto"}))
        if requested in {"zh", "yue"} and allow_en and context and _ASCII_WORD_RE.search(context):
            requested = "auto"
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
        if isinstance(result, dict):
            raw_text = str(result.get("text", "") or "")
            detected = str(result.get("lang", "") or "")
            raw_event = str(result.get("event", "") or "")
            raw_emotion = str(result.get("emotion", "") or "")
        else:
            raw_text = str(getattr(result, "text", "") or "")
            detected = str(getattr(result, "lang", "") or "")
            raw_event = str(getattr(result, "event", "") or "")
            raw_emotion = str(getattr(result, "emotion", "") or "")
        event = parse_sensevoice_event(raw_event, raw_text)
        emotion = parse_sensevoice_emotion(raw_emotion, raw_text)
        return RecognitionResult(
            filter_hallucination(raw_text),
            normalize_language(detected, language, profiles=language_profiles),
            event=event,
            emotion=emotion,
        )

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
            except Exception:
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

    def transcribe(
        self,
        samples,
        language: str = "auto",
        context: str = "",
        language_profiles: dict[str, dict] | None = None,
    ) -> RecognitionResult:
        import numpy as np
        prof = (language_profiles or {}).get(language) or {}
        if language == "auto":
            language_name = None
        elif prof.get("qwen"):
            language_name = str(prof["qwen"])
        else:
            language_name = {
                "zh": "Chinese",
                "yue": "Cantonese",
                "en": "English",
                "ja": "Japanese",
                "ko": "Korean",
            }.get(language)
        # 国语/粤语默认允许混英语：若当前窗口含较多英文词且允许混英，放开 language=None 配合双语 context 获得最佳中英混唱识别！
        allow_en = bool(prof.get("allowEnglishMixing", language in {"zh", "yue", "auto"}))
        ctx = (context or "").strip()[:240]
        if language in {"zh", "yue"} and allow_en and ctx and len(_ASCII_WORD_RE.findall(ctx)) >= 2:
            language_name = None
        with self._lock:
            if self._closed or self._model is None:
                return RecognitionResult("", "unknown")
            audio_arg = (np.asarray(samples, dtype=np.float32), 16000)
            if ctx:
                try:
                    results = self._model.transcribe(audio=audio_arg, language=language_name, context=ctx)
                except TypeError:
                    results = self._model.transcribe(audio=audio_arg, language=language_name)
            else:
                results = self._model.transcribe(audio=audio_arg, language=language_name)
        if not results:
            return RecognitionResult("", "unknown")
        first = results[0]
        return RecognitionResult(
            filter_hallucination(first.text),
            normalize_language(first.language, language, profiles=language_profiles),
        )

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
    """FireRedASR-AED-L int8（sherpa-onnx 原生推理，中文/方言/带伴奏演唱字准率极高且免装 PyTorch）。"""

    def __init__(self, directory: Path, threads: int | None = None):
        import sherpa_onnx
        self._lock = threading.Lock()
        self._closed = False
        self._directory = directory
        self._threads = default_cpu_threads(threads)
        self._sherpa = sherpa_onnx
        self.device = "cpu"
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_fire_red_asr(
            encoder=str(directory / "encoder.int8.onnx"),
            decoder=str(directory / "decoder.int8.onnx"),
            tokens=str(directory / "tokens.txt"),
            num_threads=self._threads,
            debug=False,
        )

    def _decode_chunk(self, chunk) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(16000, chunk)
        self._recognizer.decode_stream(stream)
        return filter_hallucination(getattr(stream.result, "text", ""))

    def transcribe(
        self,
        samples,
        language: str = "auto",
        context: str = "",
        language_profiles: dict[str, dict] | None = None,
    ) -> RecognitionResult:
        import numpy as np
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        max_samples = int(16000 * MAX_FIRERED_SECONDS)
        with self._lock:
            if self._closed or self._recognizer is None:
                return RecognitionResult("", "unknown")
            if arr.size <= max_samples:
                text = self._decode_chunk(arr)
            else:
                # FireRedASR-AED-L 超过 60s 易幻听、超过 200s 位置编码报错：自动切为 <=55s 安全段拼接。
                parts: list[str] = []
                for start in range(0, arr.size, max_samples):
                    piece = arr[start:start + max_samples]
                    if piece.size < 1600:
                        continue
                    part_text = self._decode_chunk(piece)
                    if part_text:
                        parts.append(part_text)
                text = " ".join(parts).strip()
        # FireRedASR 原生支持普通话/粤语/方言/英语但不输出语种标签，auto 模式不硬编码 "zh" 以免误锁粤语！
        return RecognitionResult(text, normalize_language("", language, profiles=language_profiles))

    def warmup(self):
        import numpy as np
        self.transcribe(np.zeros(int(16000 * WARMUP_SECONDS), dtype="float32"), "auto")

    def close(self):
        with self._lock:
            self._closed = True
            self._recognizer = None


def create_asr(tier: str, directory: Path, threads: int | None = None):
    if tier == "low":
        return SenseVoiceASR(directory, threads)
    if tier == "firered":
        return FireRedASR(directory, threads)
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
