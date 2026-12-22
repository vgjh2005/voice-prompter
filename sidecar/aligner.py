"""离线强制对齐与自动 LRC 时间轴生成引擎（基于 Qwen3-ForcedAligner-0.6B）。

设计要点：
1. 顶层仅导入 Python 标准库，确保 0 依赖裸环境不报错；
2. 8GB 显存安全纪律：加载 Aligner 前先在 `asr_lock` 下释放已加载的 ASR 模型并清显存，
   CUDA 统一使用 `torch.float16`，任务结束后立刻卸载释放显存；
3. 支持 ≤5 分钟单次对齐以及超 5 分钟歌曲按低能量停顿点自动分段拼接；
4. 提供纯 Python 逐字时间戳到原始歌词行的单调映射与标准 `[mm:ss.xx]` LRC 合成器。
"""
from __future__ import annotations

import gc
import os
import re
import threading
from pathlib import Path
from typing import Callable

ALIGNER_SUPPORTED_LANGUAGES = (
    "Chinese",
    "Cantonese",
    "English",
    "Japanese",
    "Korean",
    "French",
    "German",
    "Spanish",
    "Portuguese",
    "Italian",
    "Russian",
)

_ALIGNER_LANG_MAP = {
    "zh": "Chinese",
    "chinese": "Chinese",
    "mandarin": "Chinese",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "fr": "French",
    "french": "French",
    "de": "German",
    "german": "German",
    "es": "Spanish",
    "spanish": "Spanish",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "it": "Italian",
    "italian": "Italian",
    "ru": "Russian",
    "russian": "Russian",
}

_LRC_TAG_RE = re.compile(r"\[(?:\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?|(?:ti|ar|al|by|offset)\s*:[^\]]*)\]", re.IGNORECASE)
_STRIP_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]+")


def resolve_aligner_language(language: str, language_profiles: dict[str, dict] | None = None) -> str:
    """将插件语言代码或自定义语言包映射为 Qwen3-ForcedAligner 官方 11 语种名。"""
    key = (language or "zh").strip()
    if key in ALIGNER_SUPPORTED_LANGUAGES:
        return key
    low = key.lower()
    if language_profiles and low in language_profiles:
        mapped = str((language_profiles[low] or {}).get("aligner") or "").strip()
        if mapped in ALIGNER_SUPPORTED_LANGUAGES:
            return mapped
    return _ALIGNER_LANG_MAP.get(low, "Chinese")


def format_lrc_timestamp(seconds: float) -> str:
    sec = max(0.0, float(seconds))
    total_cs = int(round(sec * 100.0))
    minutes = total_cs // 6000
    rem_cs = total_cs % 6000
    secs = rem_cs // 100
    cs = rem_cs % 100
    return f"[{minutes:02d}:{secs:02d}.{cs:02d}]"


def clean_lyric_lines(raw_text: str) -> list[str]:
    """清理纯文本或旧 LRC 歌词，返回可对齐的有效歌词行列表。"""
    lines: list[str] = []
    for raw in (raw_text or "").splitlines():
        stripped = _LRC_TAG_RE.sub("", raw).strip()
        if not stripped:
            continue
        if _STRIP_PUNCT_RE.sub("", stripped):
            lines.append(stripped)
    return lines


def _norm_token(text: str) -> str:
    return _STRIP_PUNCT_RE.sub("", (text or "")).lower()


def map_aligned_items_to_lines(
    lines: list[str],
    items: list[tuple[str, float, float]],
    total_duration: float = 0.0,
) -> list[tuple[float, str]]:
    """将 Qwen3-ForcedAligner 输出的逐字/词时间戳单调映射到原始歌词每一行的起始时间。"""
    if not lines:
        return []
    if not items:
        step = max(2.0, total_duration / max(1, len(lines))) if total_duration > 0 else 3.0
        return [(round(i * step, 2), line) for i, line in enumerate(lines)]

    # 展开对齐项为逐字符时间轴（每个字符继承所在词的起止线性位置，兼容英文单词与中文单字）
    char_times: list[tuple[str, float]] = []
    for tok_text, start_t, end_t in items:
        norm = _norm_token(tok_text)
        if not norm:
            continue
        st = max(0.0, float(start_t))
        et = max(st, float(end_t))
        span = et - st
        n = len(norm)
        for idx, ch in enumerate(norm):
            t = st + (span * idx / max(1, n))
            char_times.append((ch, t))

    if not char_times:
        return [(0.0, line) for line in lines]

    stream_chars = "".join(c for c, _ in char_times)
    cursor = 0
    raw_times: list[float | None] = []
    total_chars = len(stream_chars)

    for line in lines:
        ln = _norm_token(line)
        if not ln:
            raw_times.append(None)
            continue
        # 优先尝试在当前游标后的局部窗口内匹配行首 2~4 个字符，防止跳过重复副歌
        probe_len = min(len(ln), 4)
        found = -1
        for k in range(probe_len, 0, -1):
            probe = ln[:k]
            window_end = min(total_chars, cursor + max(80, len(ln) * 3))
            pos = stream_chars.find(probe, cursor, window_end)
            if pos == -1:
                pos = stream_chars.find(probe, cursor)
            if pos != -1:
                found = pos
                break
        if found != -1:
            raw_times.append(char_times[found][1])
            cursor = min(total_chars, found + max(1, min(len(ln), 2)))
            # 推进游标至该行末尾附近，避免同一行后半句干扰下一行
            tail_probe = ln[-min(len(ln), 3):]
            end_search_limit = min(total_chars, found + len(ln) + 12)
            tail_pos = stream_chars.find(tail_probe, found, end_search_limit)
            if tail_pos != -1:
                cursor = min(total_chars, tail_pos + len(tail_probe))
            else:
                cursor = min(total_chars, found + len(ln))
        else:
            raw_times.append(None)

    # 填补缺失时间戳并保证单调递增
    filled: list[tuple[float, str]] = []
    last_t = 0.0
    for i, line in enumerate(lines):
        t = raw_times[i]
        if t is None:
            # 向前/向后线性插值
            next_t = None
            next_idx = i + 1
            while next_idx < len(lines):
                if raw_times[next_idx] is not None:
                    next_t = raw_times[next_idx]
                    break
                next_idx += 1
            if next_t is not None and next_t > last_t:
                t = last_t + (next_t - last_t) / max(2, next_idx - i + 1)
            else:
                t = last_t + 0.5
        t = max(last_t, float(t))
        filled.append((round(t, 2), line))
        last_t = t
    return filled


def build_lrc_from_line_times(
    line_times: list[tuple[float, str]],
    *,
    title: str = "",
    artist: str = "",
) -> str:
    """将 `(start_seconds, lyric_line)` 列表格式化为标准 LRC 文件内容。"""
    out: list[str] = []
    if title:
        out.append(f"[ti:{title.strip()}]")
    if artist:
        out.append(f"[ar:{artist.strip()}]")
    out.append("[by:VoicePrompterV2-Qwen3ForcedAligner]")
    for ts, line in line_times:
        out.append(f"{format_lrc_timestamp(ts)}{line}")
    return "\n".join(out) + "\n"


def _load_audio_16k_mono(audio_path: Path):
    import numpy as np
    try:
        import librosa
        pcm, _sr = librosa.load(str(audio_path), sr=16000, mono=True)
        return np.asarray(pcm, dtype=np.float32)
    except Exception:
        import soundfile as sf
        import soxr
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
        if int(sr) != 16000:
            mono = soxr.resample(mono, int(sr), 16000).astype(np.float32)
        return mono


def _find_low_energy_split(pcm, target_sample: int, search_radius: int = 16000 * 8) -> int:
    """在目标切分点附近 ±8 秒内寻找能量最低的停顿点，避免从人声正中切断。"""
    import numpy as np
    lo = max(16000, target_sample - search_radius)
    hi = min(pcm.size - 16000, target_sample + search_radius)
    if hi <= lo:
        return min(pcm.size, max(0, target_sample))
    frame = 1600  # 100ms
    best_pos = target_sample
    best_e = float("inf")
    for pos in range(lo, hi - frame, frame):
        seg = pcm[pos:pos + frame]
        e = float(np.mean(seg * seg))
        if e < best_e:
            best_e = e
            best_pos = pos + frame // 2
    return best_pos


def align_audio_to_lrc(
    *,
    audio_path: str | Path,
    lyrics_text: str,
    model_dir: str | Path,
    language: str = "zh",
    language_profiles: dict[str, dict] | None = None,
    title: str = "",
    artist: str = "",
    asr_lock: threading.Lock | None = None,
    release_asr_cb: Callable[[], None] | None = None,
    on_progress: Callable[[int, str, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> dict:
    """使用本地 Qwen3-ForcedAligner-0.6B 为音频与纯文本歌词离线生成精准 LRC。"""
    def report(pct: int, stage: str, msg: str) -> None:
        if on_progress is not None:
            on_progress(pct, stage, msg)

    def check_cancel() -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("离线 LRC 打轴任务已取消")

    src_audio = Path(audio_path)
    if not src_audio.is_file():
        raise FileNotFoundError(f"找不到音频文件：{src_audio}")
    aligner_dir = Path(model_dir)
    if not (aligner_dir / "model.safetensors").is_file():
        raise FileNotFoundError("尚未下载离线打轴模型（Qwen3-ForcedAligner-0.6B），请先在“语音识别与模型管理”中勾选部署。")

    lines = clean_lyric_lines(lyrics_text)
    if not lines:
        raise ValueError("歌词文本为空，请先输入或选择纯文本歌词。")

    aligner_lang = resolve_aligner_language(language, language_profiles)
    check_cancel()
    report(8, "decoding", f"正在解码音频并重采样至 16kHz：{src_audio.name}…")
    pcm = _load_audio_16k_mono(src_audio)
    duration = float(pcm.size) / 16000.0
    if duration < 1.0:
        raise ValueError("音频过短（不足 1 秒），无法进行歌词对齐。")

    check_cancel()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        import numpy  # noqa: F401  # 防止 Windows 上 torch._C 嵌套导入 numpy 死锁
    except ImportError:
        pass
    import torch
    from qwen_asr import Qwen3ForcedAligner

    lock = asr_lock or threading.Lock()
    model = None
    device_used = "cpu"
    all_items: list[tuple[str, float, float]] = []

    with lock:
        if release_asr_cb is not None:
            report(16, "loading", "正在临时释放常驻识别模型显存以确保 8GB 显卡安全加载打轴模型…")
            release_asr_cb()
        check_cancel()
        report(24, "loading", f"正在加载 Qwen3-ForcedAligner-0.6B（语言：{aligner_lang}）…")
        try:
            if torch.cuda.is_available():
                try:
                    model = Qwen3ForcedAligner.from_pretrained(
                        str(aligner_dir), dtype=torch.float16, device_map="cuda:0", local_files_only=True,
                    )
                    device_used = "cuda"
                except Exception:
                    gc.collect()
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    model = Qwen3ForcedAligner.from_pretrained(
                        str(aligner_dir), dtype=torch.float32, device_map="cpu", local_files_only=True,
                    )
                    device_used = "cpu"
            else:
                model = Qwen3ForcedAligner.from_pretrained(
                    str(aligner_dir), dtype=torch.float32, device_map="cpu", local_files_only=True,
                )
                device_used = "cpu"

            check_cancel()
            max_chunk_sec = 280.0
            if duration <= max_chunk_sec:
                report(48, "aligning", f"正在离线强制对齐全曲（时长 {duration:.1f} 秒，共 {len(lines)} 句，设备：{device_used}）…")
                joined = "\n".join(lines)
                results = model.align(audio=(pcm, 16000), text=joined, language=aligner_lang)
                if results:
                    for it in results[0]:
                        all_items.append((str(getattr(it, "text", "")), float(getattr(it, "start_time", 0.0)), float(getattr(it, "end_time", 0.0))))
            else:
                # 超过 4 分 40 秒的歌曲：按低能量停顿点分段，并按时长比例分配歌词段对齐
                boundaries = [0]
                pos = int(260 * 16000)
                while pos < pcm.size - int(30 * 16000):
                    sp = _find_low_energy_split(pcm, pos)
                    if sp <= boundaries[-1] + 16000:
                        break
                    boundaries.append(sp)
                    pos = sp + int(260 * 16000)
                boundaries.append(pcm.size)
                n_chunks = len(boundaries) - 1
                total_weight = sum(max(1, len(_norm_token(ln))) for ln in lines)
                line_cursor = 0
                for ci in range(n_chunks):
                    check_cancel()
                    s0, s1 = boundaries[ci], boundaries[ci + 1]
                    chunk_ratio = (s1 - s0) / max(1, pcm.size)
                    if ci == n_chunks - 1:
                        chunk_lines = lines[line_cursor:]
                    else:
                        target_w = total_weight * chunk_ratio
                        acc = 0
                        end_idx = line_cursor
                        while end_idx < len(lines) - (n_chunks - ci - 1) and acc < target_w:
                            acc += max(1, len(_norm_token(lines[end_idx])))
                            end_idx += 1
                        end_idx = max(line_cursor + 1, end_idx)
                        chunk_lines = lines[line_cursor:end_idx]
                        line_cursor = end_idx
                    if not chunk_lines:
                        continue
                    pct = 35 + int((ci / max(1, n_chunks)) * 50)
                    report(pct, "aligning", f"正在分段对齐（第 {ci + 1}/{n_chunks} 段，共 {len(chunk_lines)} 句）…")
                    offset_sec = s0 / 16000.0
                    results = model.align(audio=(pcm[s0:s1], 16000), text="\n".join(chunk_lines), language=aligner_lang)
                    if results:
                        for it in results[0]:
                            all_items.append((
                                str(getattr(it, "text", "")),
                                offset_sec + float(getattr(it, "start_time", 0.0)),
                                offset_sec + float(getattr(it, "end_time", 0.0)),
                            ))
        finally:
            model = None
            gc.collect()
            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    check_cancel()
    report(92, "formatting", "正在将逐字时间戳汇总为逐行 LRC 时间轴…")
    line_times = map_aligned_items_to_lines(lines, all_items, total_duration=duration)
    lrc_text = build_lrc_from_line_times(line_times, title=title or src_audio.stem, artist=artist)
    report(100, "done", f"离线 LRC 打轴完成（共 {len(line_times)} 句，音频时长 {duration:.1f} 秒，设备：{device_used}）")
    return {
        "lrcText": lrc_text,
        "lineCount": len(line_times),
        "duration": round(duration, 2),
        "language": aligner_lang,
        "device": device_used,
    }
