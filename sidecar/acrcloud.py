"""纯标准库 ACRCloud 听歌识曲 + 纯哼唱识别客户端（零第三方依赖）。

同时覆盖两大场景：
1. 伴奏 / 原唱音频指纹识别（metadata.music，含精确 play_offset_ms 当前播放秒数与 duration_ms 总时长）；
2. 纯人声哼唱识别（metadata.humming，无需歌词，“嗯嗯嗯/啦啦啦”即可识别歌名与歌手）。

参考 ACRCloud 官方 v1/identify 协议（HMAC-SHA1 + multipart/form-data）。
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import time
import urllib.error
import urllib.request
import uuid
import wave
from dataclasses import asdict, dataclass

import numpy as np

USER_AGENT = "VoicePrompterV2/2.0 (ACRCloud Client)"


@dataclass
class AcrMatch:
    title: str
    artist: str
    match_type: str        # "music" | "humming"
    score: float           # 0.0 ~ 1.0
    duration_seconds: float = 0.0
    play_offset_seconds: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def pcm_float32_to_wav_bytes(pcm: np.ndarray, sample_rate: int = 16000, max_seconds: float = 12.0) -> bytes:
    """将 float32 单声道音频转为 ACRCloud 推荐的 16kHz 16-bit PCM WAV 字节流。"""
    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    max_len = int(sample_rate * max_seconds)
    if arr.size > max_len:
        # 截取最核心的前 max_seconds 秒（ACRCloud 推荐 8~12 秒）
        arr = arr[:max_len]
    int16_samples = np.clip(arr * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(int16_samples.tobytes())
    return buf.getvalue()


def build_acr_signature(access_key: str, access_secret: str, timestamp: str, data_type: str = "audio") -> str:
    string_to_sign = "\n".join([
        "POST",
        "/v1/identify",
        access_key,
        data_type,
        "1",
        timestamp,
    ])
    digest = hmac.new(
        access_secret.encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha1,
    ).digest()
    return base64.b64encode(digest).decode("ascii")


def _encode_multipart(fields: dict[str, str], file_field: str, filename: str, file_bytes: bytes) -> tuple[bytes, str]:
    boundary = "----VoicePrompterACR" + uuid.uuid4().hex
    parts: list[bytes] = []
    for key, val in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{key}"\r\n\r\n'
            f"{val}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
    )
    parts.append(file_bytes)
    parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def parse_acr_response(data: dict) -> list[AcrMatch]:
    """解析 ACRCloud 返回的 music（原曲/伴奏指纹）与 humming（纯哼唱）候选列表。"""
    if not isinstance(data, dict):
        return []
    status = data.get("status") or {}
    if int(status.get("code", -1)) != 0:
        return []
    meta = data.get("metadata") or {}
    matches: list[AcrMatch] = []
    seen: set[tuple[str, str]] = set()

    def consume(items, kind: str):
        if not isinstance(items, list):
            return
        for item in items:
            if not isinstance(item, dict):
                continue
            title = str(item.get("title") or "").strip()
            artists = item.get("artists") or []
            artist = " / ".join(
                str(a.get("name") or "").strip() for a in artists if isinstance(a, dict) and a.get("name")
            )
            if not title:
                continue
            key = (title.lower(), artist.lower())
            if key in seen:
                continue
            seen.add(key)
            raw_score = float(item.get("score") or (90.0 if kind == "music" else 70.0))
            norm_score = raw_score / 100.0 if raw_score > 1.0 else raw_score
            dur_ms = float(item.get("duration_ms") or 0.0)
            off_ms = float(item.get("play_offset_ms") or 0.0)
            matches.append(
                AcrMatch(
                    title=title,
                    artist=artist,
                    match_type=kind,
                    score=round(max(0.0, min(1.0, norm_score)), 3),
                    duration_seconds=round(dur_ms / 1000.0, 2),
                    play_offset_seconds=round(off_ms / 1000.0, 2),
                )
            )

    # 原曲/伴奏指纹置信度最高，优先排前；纯哼唱结果紧随其后。
    consume(meta.get("music"), "music")
    consume(meta.get("humming"), "humming")
    matches.sort(key=lambda m: (m.match_type == "music", m.score), reverse=True)
    return matches[:5]


def identify_audio(
    pcm: np.ndarray,
    *,
    host: str,
    access_key: str,
    access_secret: str,
    sample_rate: int = 16000,
    timeout: float = 8.0,
) -> tuple[list[AcrMatch], str]:
    """调用 ACRCloud /v1/identify 同时进行伴奏指纹 + 纯哼唱识别。

    返回 (matches, error_message)。未配置凭证时直接返回 ([], "")。
    """
    host = (host or "").strip().removeprefix("https://").removeprefix("http://").strip("/")
    access_key = (access_key or "").strip()
    access_secret = (access_secret or "").strip()
    if not (host and access_key and access_secret):
        return [], ""

    wav_bytes = pcm_float32_to_wav_bytes(pcm, sample_rate=sample_rate)
    timestamp = str(int(time.time()))
    signature = build_acr_signature(access_key, access_secret, timestamp, data_type="audio")
    fields = {
        "access_key": access_key,
        "sample_bytes": str(len(wav_bytes)),
        "timestamp": timestamp,
        "signature": signature,
        "data_type": "audio",
        "signature_version": "1",
    }
    body, content_type = _encode_multipart(fields, "sample", "clip.wav", wav_bytes)
    url = f"https://{host}/v1/identify"
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={"Content-Type": content_type, "User-Agent": USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
    except Exception as exc:
        return [], f"ACRCloud 请求失败：{exc}"

    status = data.get("status") or {}
    code = int(status.get("code", -1))
    if code == 0:
        return parse_acr_response(data), ""
    if code == 1001:
        # 1001 = No result（正常未匹配，不算系统错误）
        return [], ""
    return [], f"ACRCloud 返回错误({code})：{status.get('msg', '')}"
