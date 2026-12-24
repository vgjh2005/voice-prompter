"""本地 ASR 引擎封装（SenseVoiceSmall ONNX + FireRedASR-AED-L ONNX + Qwen3-ASR）与滚动窗口增量去重。"""
from __future__ import annotations

import gc
import importlib
import os
import re
import sys
import threading
import types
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
    """按本机 CPU 核心自动计算 ONNX 推理最优线程数（实测 12 核机器上 8 线程兼顾 SenseVoice 与 FireRed 最低延迟）。"""
    if requested is not None and int(requested) > 0:
        return max(1, min(16, int(requested)))
    cores = os.cpu_count() or 4
    return max(2, min(8, (cores * 2) // 3))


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
            if self._recognizer is None:
                self._language = requested
                self._load()
            stream = self._recognizer.create_stream()
            stream.set_option("language", requested)
            arr = samples if (isinstance(samples, np.ndarray) and samples.dtype == np.float32 and samples.flags["C_CONTIGUOUS"]) else np.ascontiguousarray(samples, dtype=np.float32)
            stream.accept_waveform(16000, arr)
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


class _LazyNagisaModule(types.ModuleType):
    """延后加载重型日语分词库 nagisa（省去 ~20-25 秒冷启动），仅在实际调用其属性时按需真正导入。"""

    def __getattr__(self, name: str):
        if sys.modules.get("nagisa") is self:
            sys.modules.pop("nagisa", None)
        real = importlib.import_module("nagisa")
        return getattr(real, name)


def _nullcontext():
    from contextlib import nullcontext
    return nullcontext()


def _install_lazy_nagisa_stub() -> None:
    if "nagisa" not in sys.modules:
        sys.modules["nagisa"] = _LazyNagisaModule("nagisa")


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
        _install_lazy_nagisa_stub()
        import torch
        try:
            torch._dynamo.config.disable = True
        except Exception:
            pass
        from qwen_asr import Qwen3ASRModel
        self._lock = threading.Lock()
        self._closed = False
        self._torch = torch
        use_cuda = bool(torch.cuda.is_available())
        if use_cuda:
            # 按显卡架构算力与显存自适应选择最优精度与注意力实现：
            # - Pascal sm_61（如 GTX 1070 8GB）无 Tensor Core，FP16 算力弱于 FP32 且无 FlashAttention：
            #   0.6B（medium）用 FP32 + eager 实测仅占 3.51GB 显存，热机提速 2.15x、推理提速 21%+；
            #   1.7B（high）在 8GB 显存下使用 FP16 + eager 防止 OOM（>=10GB 显存再用 FP32）。
            # - Volta/Turing (sm_7x) 使用 FP16 + sdpa；Ampere+ (sm_8x+) 使用 BF16 + sdpa。
            cc_major = 7
            total_vram_gb = 8.0
            try:
                cc_major, _ = torch.cuda.get_device_capability(0)
                total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            except Exception:
                pass
            if cc_major >= 8:
                target_dtype = torch.bfloat16
                attn_impl = "sdpa"
            elif cc_major >= 7:
                target_dtype = torch.float16
                attn_impl = "sdpa"
            else:
                attn_impl = "eager"
                if (tier == "medium" and total_vram_gb >= 5.5) or (tier == "high" and total_vram_gb >= 10.0):
                    target_dtype = torch.float32
                else:
                    target_dtype = torch.float16
            try:
                load_kwargs = dict(
                    dtype=target_dtype,
                    device_map="cuda:0",
                    local_files_only=True,
                    max_inference_batch_size=1,
                    max_new_tokens=64,
                )
                try:
                    self._model = Qwen3ASRModel.from_pretrained(str(directory), attn_implementation=attn_impl, **load_kwargs)
                except TypeError:
                    self._model = Qwen3ASRModel.from_pretrained(str(directory), **load_kwargs)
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
                    local_files_only=True, max_inference_batch_size=1, max_new_tokens=64,
                )
                self.device = "cpu"
        else:
            self._model = Qwen3ASRModel.from_pretrained(
                str(directory), dtype=torch.float32, device_map="cpu",
                local_files_only=True, max_inference_batch_size=1, max_new_tokens=64,
            )
            self.device = "cpu"
        # 一次性补齐 pad_token_id 与清理无效采样参数，消除每次 generate() 的冗余校验与日志输出开销
        try:
            gen_cfg = getattr(getattr(self._model, "model", None), "generation_config", None)
            if gen_cfg is not None:
                if getattr(gen_cfg, "pad_token_id", None) is None and getattr(gen_cfg, "eos_token_id", None) is not None:
                    eos = gen_cfg.eos_token_id
                    gen_cfg.pad_token_id = eos[0] if isinstance(eos, (list, tuple)) else eos
                if hasattr(gen_cfg, "do_sample") and not gen_cfg.do_sample and hasattr(gen_cfg, "temperature"):
                    gen_cfg.temperature = None
        except Exception:
            pass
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
            audio_arg = (np.ascontiguousarray(samples, dtype=np.float32), 16000)
            torch_mod = getattr(self, "_torch", None)
            ctx_mgr = torch_mod.inference_mode() if torch_mod is not None else _nullcontext()
            with ctx_mgr:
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




class LlamaVulkanASR:
    """基于 llama.cpp (llama-server.exe) 的 Qwen3-ASR GGUF 引擎（免 PyTorch，支持 Vulkan GPU / CPU 自适应与强制切换）。"""

    def __init__(
        self,
        directory: Path,
        tier: str,
        threads: int | None = None,
        compute_device: str = "auto",
        model_dir: str | Path | None = None,
    ):
        self.directory = Path(directory)
        self.tier = tier
        self.threads = default_cpu_threads(threads)
        self.compute_device = (compute_device or "auto").strip().lower()
        if self.compute_device not in {"auto", "gpu", "cpu"}:
            self.compute_device = "auto"
        self._model_dir = Path(model_dir) if model_dir else self.directory.parent
        self._lock = threading.RLock()
        self._closed = False
        self._proc = None
        self._port = 0
        self._active_device = "cpu"
        self._opener = None
        self._model_path, self._mmproj_path = self._resolve_gguf_files()
        self._start_server()

    def _resolve_gguf_files(self) -> tuple[Path, Path]:
        ggufs = sorted(self.directory.glob("*.gguf"))
        mmproj = [p for p in ggufs if p.name.lower().startswith("mmproj")]
        models = [p for p in ggufs if not p.name.lower().startswith("mmproj")]
        if not models or not mmproj:
            raise FileNotFoundError(f"GGUF 模型目录缺少主模型或 mmproj 文件：{self.directory}")
        return models[0], mmproj[0]

    @staticmethod
    def _alloc_port() -> int:
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def _wait_health(self, proc, port: int, timeout: float = 60.0) -> bool:
        import time
        import urllib.request
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._closed:
                return False
            if proc.poll() is not None:
                return False
            try:
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        return True
            except Exception:
                pass
            time.sleep(0.12)
        return False

    def _spawn_once(self, server_exe: Path, ngl: int) -> tuple[object, int]:
        import subprocess
        port = self._alloc_port()
        cmd = [
            str(server_exe),
            "-m", str(self._model_path),
            "--mmproj", str(self._mmproj_path),
            "--host", "127.0.0.1",
            "--port", str(port),
            "-ngl", str(ngl),
            "-t", str(self.threads),
            "-c", "1024",
            "-np", "1",
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )
        if not self._wait_health(proc, port, timeout=75.0):
            self._terminate_proc(proc)
            raise RuntimeError(f"llama-server 启动失败或超时（ngl={ngl}）")
        return proc, port

    @staticmethod
    def _terminate_proc(proc) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except Exception:
                    proc.kill()
                    try:
                        proc.wait(timeout=3.0)
                    except Exception:
                        pass
        except Exception:
            pass

    def _start_server(self) -> None:
        import atexit
        import urllib.request
        from .runtime_manager import find_llama_server

        server_exe = find_llama_server(self._model_dir)
        if server_exe is None:
            raise RuntimeError("未找到 llama-server.exe，请在“语音识别与模型智能部署”中部署 Vulkan/CPU 轻量推理引擎")

        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if self.compute_device == "cpu":
            attempts = [(0, "cpu")]
        elif self.compute_device == "gpu":
            attempts = [(99, "gpu")]
        else:
            attempts = [(99, "gpu"), (0, "cpu")]

        last_err: Exception | None = None
        for ngl, dev_label in attempts:
            try:
                proc, port = self._spawn_once(server_exe, ngl)
                self._proc = proc
                self._port = port
                self._active_device = dev_label
                atexit.register(self.close)
                return
            except Exception as exc:
                last_err = exc
        raise RuntimeError(f"无法启动 {self.tier} GGUF 引擎：{last_err}") from last_err

    @staticmethod
    def _encode_wav_b64(samples) -> str:
        import base64
        import io
        import wave
        import numpy as np

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        arr = np.clip(arr, -1.0, 1.0)
        pcm16 = (arr * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm16.tobytes())
        return base64.b64encode(buf.getvalue()).decode("ascii")

    @staticmethod
    def _parse_asr_text(raw: str) -> str:
        txt = (raw or "").strip()
        if "<asr_text>" in txt:
            txt = txt.split("<asr_text>", 1)[-1].strip()
        return txt

    def transcribe(
        self,
        samples,
        language: str = "auto",
        context: str = "",
        language_profiles: dict[str, dict] | None = None,
    ) -> RecognitionResult:
        import json
        import urllib.request

        with self._lock:
            if self._closed or self._proc is None:
                return RecognitionResult("", normalize_language("", language, profiles=language_profiles))
            b64 = self._encode_wav_b64(samples)
            content: list[dict] = [{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]
            payload = {
                "model": self.tier,
                "messages": [{"role": "user", "content": content}],
                "temperature": 0.0,
                "max_tokens": 96,
            }
            req = urllib.request.Request(
                f"http://127.0.0.1:{self._port}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self._opener.open(req, timeout=45.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw = str((data.get("choices") or [{}])[0].get("message", {}).get("content") or "")
        text = filter_hallucination(self._parse_asr_text(raw))
        return RecognitionResult(text, normalize_language("", language, profiles=language_profiles))

    def warmup(self):
        import numpy as np
        self.transcribe(np.zeros(int(16000 * WARMUP_SECONDS), dtype="float32"), "auto")

    def close(self):
        with self._lock:
            self._closed = True
            proc, self._proc = self._proc, None
            self._port = 0
        self._terminate_proc(proc)


def create_asr(
    tier: str,
    directory: Path,
    threads: int | None = None,
    compute_device: str = "auto",
    model_dir: str | Path | None = None,
):
    if tier == "low":
        return SenseVoiceASR(directory, threads)
    if tier in {"medium_gguf", "high_gguf"}:
        return LlamaVulkanASR(directory, tier, threads=threads, compute_device=compute_device, model_dir=model_dir)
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
