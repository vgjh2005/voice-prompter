"""内置多格式原生流式伴奏播放器（PyAV + sounddevice 零转码直播主引擎，Windows MCI 兜底）。

特点：
- 主引擎（PyAV + sounddevice）：零转码、毫秒级直播 MP3 / M4A / AAC / FLAC / OGG / OPUS / WAV / WMA / ALAC 等全格式，
  实时流式解码输出立体声 PCM，精确到采样点的播放进度与毫秒级跳转，彻底告别 MCI 编解码器限制与转码延迟；
- 兜底引擎（Windows winmm.dll MCI）：在无 PyAV 的极简零依赖运行环境中自动降级接管 WAV/MP3；
- 播放期间每 250ms 通过回调回报精确的 position / duration / playing，直接驱动提词器伴奏时间轴同步。
"""
from __future__ import annotations

import collections
import ctypes
import hashlib
import os
import queue
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_MCI_ALIAS = "vp2_acc_player"
_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
_OUT_SR = 44100
_OUT_CHANNELS = 2
_BLOCK_FRAMES = 1024
_MAX_BUFFER_FRAMES = _OUT_SR * 1  # 约 1 秒 PCM 缓冲，内存 <360 KB 且 seek 零滞后

try:
    import av as _av  # type: ignore
    import numpy as _np  # type: ignore
    import sounddevice as _sd  # type: ignore
    try:
        _av.logging.set_level(_av.logging.ERROR)
    except Exception:
        pass
    _HAS_AV_ENGINE = True
except Exception:
    _av = None
    _np = None
    _sd = None
    _HAS_AV_ENGINE = False


def _mci_send(cmd: str) -> tuple[int, str]:
    buf = ctypes.create_unicode_buffer(512)
    err = ctypes.windll.winmm.mciSendStringW(cmd, buf, 511, 0)
    return int(err), buf.value.strip()


def _mci_error_text(err_code: int) -> str:
    if err_code == 0:
        return ""
    buf = ctypes.create_unicode_buffer(256)
    ok = ctypes.windll.winmm.mciGetErrorStringW(err_code, buf, 255)
    return buf.value.strip() if ok else f"MCI error {err_code}"


def _guess_audio_ext(url: str, content_type: str = "") -> str:
    ct = (content_type or "").lower()
    if "mpeg" in ct or "mp3" in ct:
        return ".mp3"
    if "wav" in ct:
        return ".wav"
    if "mp4" in ct or "m4a" in ct or "aac" in ct:
        return ".m4a"
    if "flac" in ct:
        return ".flac"
    if "ogg" in ct or "opus" in ct:
        return ".ogg"
    path = urllib.parse.urlparse(url).path.lower()
    for ext in (".mp3", ".wav", ".m4a", ".flac", ".aac", ".wma", ".ogg", ".opus", ".webm"):
        if path.endswith(ext):
            return ext
    return ".mp3"


class _AvStreamSession:
    """单个音轨的 PyAV 流式解码 + sounddevice 实时播放会话（零转码、毫秒级 seek）。"""

    def __init__(self, path_str: str, volume_getter) -> None:
        assert _av is not None and _np is not None and _sd is not None
        self._path = path_str
        self._volume_getter = volume_getter
        self._container = _av.open(path_str)
        if not self._container.streams.audio:
            self._container.close()
            raise RuntimeError("文件中未包含音频轨道")
        self._stream = self._container.streams.audio[0]
        self._stream.thread_type = "AUTO"
        dur = 0.0
        if self._container.duration is not None and self._container.duration > 0:
            dur = float(self._container.duration) / float(_av.time_base)
        elif self._stream.duration is not None and self._stream.time_base is not None:
            dur = float(self._stream.duration * self._stream.time_base)
        self.duration: float = max(0.0, dur)

        self._pcm_lock = threading.Lock()
        self._pcm_cond = threading.Condition(self._pcm_lock)
        self._pcm_queue: collections.deque = collections.deque()
        self._buffered_frames = 0
        self._partial = None
        self._partial_pos = 0

        self._stop_ev = threading.Event()
        self._seek_target: float | None = None
        self._eof_decoded = False
        self._eof_played = False
        self._paused = False
        self._seek_base_sec = 0.0
        self._played_samples = 0

        self._decode_thread: threading.Thread | None = None
        self._out_stream = None

    @property
    def position(self) -> float:
        with self._pcm_lock:
            pos = self._seek_base_sec + (self._played_samples / float(_OUT_SR))
        if self.duration > 0.0:
            return min(self.duration, max(0.0, pos))
        return max(0.0, pos)

    @property
    def ended(self) -> bool:
        with self._pcm_lock:
            return self._eof_played

    def start(self) -> None:
        self._decode_thread = threading.Thread(target=self._decode_loop, name="AvDecodeWorker", daemon=True)
        self._decode_thread.start()
        # 等待首批 PCM 落入缓冲（通常 <10ms），保证首帧不爆音、无静音抖动
        deadline = time.monotonic() + 0.35
        with self._pcm_cond:
            while self._buffered_frames == 0 and not self._eof_decoded and not self._stop_ev.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._pcm_cond.wait(timeout=rem)

        self._out_stream = _sd.OutputStream(
            samplerate=_OUT_SR,
            channels=_OUT_CHANNELS,
            dtype="float32",
            blocksize=_BLOCK_FRAMES,
            callback=self._audio_callback,
        )
        self._out_stream.start()

    def set_paused(self, paused: bool) -> None:
        with self._pcm_lock:
            self._paused = bool(paused)

    def seek(self, seconds: float) -> float:
        target = max(0.0, float(seconds))
        if self.duration > 0.0:
            target = min(self.duration, target)
        with self._pcm_cond:
            self._seek_target = target
            self._pcm_queue.clear()
            self._buffered_frames = 0
            self._partial = None
            self._partial_pos = 0
            self._seek_base_sec = target
            self._played_samples = 0
            self._eof_decoded = False
            self._eof_played = False
            self._pcm_cond.notify_all()
        return target

    def close(self) -> None:
        self._stop_ev.set()
        with self._pcm_cond:
            self._pcm_cond.notify_all()
        out, self._out_stream = self._out_stream, None
        if out is not None:
            try:
                out.stop()
            except Exception:
                pass
            try:
                out.close()
            except Exception:
                pass
        th, self._decode_thread = self._decode_thread, None
        if th is not None and th is not threading.current_thread():
            th.join(timeout=1.5)
        cont, self._container = self._container, None
        if cont is not None:
            try:
                cont.close()
            except Exception:
                pass

    def _decode_loop(self) -> None:
        resampler = _av.AudioResampler(format="flt", layout="stereo", rate=_OUT_SR)
        skip_until = -1.0
        est_sec = 0.0
        tb = float(self._stream.time_base) if self._stream.time_base is not None else 0.0

        while not self._stop_ev.is_set():
            # 检查是否有待执行的 seek
            with self._pcm_cond:
                req_seek = self._seek_target
                self._seek_target = None
            if req_seek is not None:
                try:
                    if req_seek <= 0.05:
                        self._container.seek(0)
                        skip_until = -1.0
                        est_sec = 0.0
                    elif tb > 0.0:
                        ts = int(req_seek / tb)
                        self._container.seek(ts, stream=self._stream, backward=True, any_frame=False)
                        skip_until = req_seek
                        est_sec = 0.0
                    else:
                        self._container.seek(int(req_seek * _av.time_base), backward=True)
                        skip_until = req_seek
                        est_sec = 0.0
                except Exception:
                    try:
                        self._container.seek(0)
                    except Exception:
                        pass
                    skip_until = req_seek
                    est_sec = 0.0
                resampler = _av.AudioResampler(format="flt", layout="stereo", rate=_OUT_SR)

            try:
                interrupted_by_seek = False
                for packet in self._container.demux(self._stream):
                    if self._stop_ev.is_set():
                        return
                    with self._pcm_lock:
                        if self._seek_target is not None:
                            interrupted_by_seek = True
                            break
                    if packet.dts is None:
                        continue
                    try:
                        frames = packet.decode()
                    except Exception:
                        continue
                    for frame in frames:
                        if self._stop_ev.is_set():
                            return
                        with self._pcm_lock:
                            if self._seek_target is not None:
                                interrupted_by_seek = True
                                break
                        frame_sr = int(getattr(frame, "sample_rate", 0) or _OUT_SR)
                        frame_dur = float(frame.samples) / float(frame_sr) if frame_sr > 0 else 0.0
                        if frame.pts is not None and tb > 0.0:
                            frame_sec = float(frame.pts) * tb
                        else:
                            frame_sec = est_sec
                        est_sec = frame_sec + frame_dur
                        if skip_until > 0.0 and (frame_sec + frame_dur) < (skip_until - 0.025):
                            continue
                        skip_until = -1.0
                        try:
                            outs = resampler.resample(frame)
                        except Exception:
                            continue
                        for out_frame in outs:
                            arr = out_frame.to_ndarray()
                            if arr.size == 0:
                                continue
                            pcm = _np.ascontiguousarray(arr.reshape(-1, _OUT_CHANNELS), dtype=_np.float32)
                            n_frames = int(pcm.shape[0])
                            with self._pcm_cond:
                                while (
                                    self._buffered_frames >= _MAX_BUFFER_FRAMES
                                    and not self._stop_ev.is_set()
                                    and self._seek_target is None
                                ):
                                    self._pcm_cond.wait(timeout=0.05)
                                if self._stop_ev.is_set():
                                    return
                                if self._seek_target is not None:
                                    interrupted_by_seek = True
                                    break
                                self._pcm_queue.append(pcm)
                                self._buffered_frames += n_frames
                                self._pcm_cond.notify_all()
                        if interrupted_by_seek:
                            break
                    if interrupted_by_seek:
                        break
                if interrupted_by_seek:
                    continue
                # 冲刷重采样器尾部
                try:
                    for out_frame in resampler.resample(None):
                        arr = out_frame.to_ndarray()
                        if arr.size:
                            pcm = _np.ascontiguousarray(arr.reshape(-1, _OUT_CHANNELS), dtype=_np.float32)
                            with self._pcm_cond:
                                self._pcm_queue.append(pcm)
                                self._buffered_frames += int(pcm.shape[0])
                                self._pcm_cond.notify_all()
                except Exception:
                    pass
                with self._pcm_cond:
                    self._eof_decoded = True
                    self._pcm_cond.notify_all()
                    # 等待可能的 seek（播完后若用户拖回进度仍可继续）或退出信号
                    while self._seek_target is None and not self._stop_ev.is_set():
                        self._pcm_cond.wait(timeout=0.2)
            except Exception:
                with self._pcm_cond:
                    self._eof_decoded = True
                    self._pcm_cond.notify_all()
                return

    def _audio_callback(self, outdata, frames: int, _time_info, _status) -> None:
        gain = float(self._volume_getter()) / 100.0
        with self._pcm_cond:
            if self._paused or self._stop_ev.is_set():
                outdata.fill(0.0)
                return
            written = 0
            while written < frames:
                if self._partial is None or self._partial_pos >= self._partial.shape[0]:
                    if not self._pcm_queue:
                        break
                    self._partial = self._pcm_queue.popleft()
                    self._partial_pos = 0
                avail = self._partial.shape[0] - self._partial_pos
                take = min(frames - written, avail)
                chunk = self._partial[self._partial_pos: self._partial_pos + take]
                if gain <= 0.0:
                    outdata[written: written + take].fill(0.0)
                elif gain >= 0.999:
                    outdata[written: written + take] = chunk
                else:
                    _np.multiply(chunk, gain, out=outdata[written: written + take])
                self._partial_pos += take
                self._buffered_frames = max(0, self._buffered_frames - take)
                written += take
            if written > 0:
                self._played_samples += written
                self._pcm_cond.notify_all()
            if written < frames:
                outdata[written: frames].fill(0.0)
                if self._eof_decoded and not self._pcm_queue and (
                    self._partial is None or self._partial_pos >= self._partial.shape[0]
                ):
                    self._eof_played = True


class BuiltinAccompanimentPlayer:
    """全格式流式伴奏播放器（优先 PyAV + sounddevice 零转码直播，无 PyAV 时自动回退 Windows MCI）。"""

    def __init__(self, on_timeline=None, on_state=None, cache_dir: str | Path | None = None):
        self._on_timeline = on_timeline
        self._on_state = on_state
        self._cache_dir = Path(cache_dir) if cache_dir else (Path(tempfile.gettempdir()) / "vp2_acc_cache")
        self._cmd_q: queue.Queue = queue.Queue()
        self._stop_event = threading.Event()
        self._load_gen = 0
        self._load_lock = threading.Lock()
        self._opened = False
        self._playing = False
        self._paused = False
        self._title = ""
        self._duration = 0.0
        self._position = 0.0
        self._volume = 85  # 0..100
        self._av_session: _AvStreamSession | None = None
        self._backend: str = ""  # "av" or "mci"
        self._thread = threading.Thread(target=self._loop, name="BuiltinAccPlayer", daemon=True)
        self._thread.start()

    @property
    def is_active(self) -> bool:
        return self._opened

    @property
    def is_playing(self) -> bool:
        return self._opened and self._playing and not self._paused

    def _emit_state(self, status: str, message: str = "", ok: bool = True, **extra) -> None:
        if self._on_state:
            try:
                self._on_state(
                    {
                        "status": status,
                        "message": message,
                        "ok": ok,
                        "title": self._title,
                        "playing": self.is_playing,
                        "paused": self._paused,
                        "position": round(self._position, 2),
                        "duration": round(self._duration, 2),
                        **extra,
                    }
                )
            except Exception:
                pass

    def _emit_timeline(self, active: bool, playing: bool) -> None:
        if self._on_timeline:
            try:
                self._on_timeline(
                    {
                        "active": active,
                        "playing": playing,
                        "position": round(self._position, 3),
                        "duration": round(self._duration, 3),
                        "title": self._title,
                        "app": "VoicePrompterBuiltin",
                    }
                )
            except Exception:
                pass

    def play_file(
        self,
        file_path: str,
        title: str = "",
        expected_duration: float = 0.0,
        on_mismatch=None,
    ) -> None:
        with self._load_lock:
            self._load_gen += 1
            gen = self._load_gen
        self._cmd_q.put(("play_file", gen, str(file_path), title or Path(file_path).stem, float(expected_duration or 0.0), on_mismatch))

    def _prune_cache(self, max_files: int = 40) -> None:
        try:
            files = [p for p in self._cache_dir.glob("track_*") if p.is_file() and not p.name.endswith(".tmp")]
            if len(files) <= max_files:
                return
            files.sort(key=lambda p: p.stat().st_mtime)
            for old in files[: len(files) - max_files]:
                try:
                    old.unlink(missing_ok=True)
                except OSError:
                    pass
        except Exception:
            pass

    def _download_parallel_ranges(
        self,
        url: str,
        req_headers: dict[str, str],
        total_bytes: int,
        tmp_path: Path,
        gen: int,
        workers: int = 4,
    ) -> bool:
        """4 线程 HTTP Range 分片并发下载，大幅缩短完整 320k 音频下载耗时的同时支持随时抢占取消。"""
        if total_bytes < 512 * 1024:
            return False
        part_size = (total_bytes + workers - 1) // workers
        ranges = []
        for i in range(workers):
            s = i * part_size
            e = min(total_bytes - 1, (i + 1) * part_size - 1)
            if s <= e:
                ranges.append((s, e))
        if len(ranges) < 2:
            return False

        with open(tmp_path, "wb") as f:
            f.truncate(total_bytes)

        write_lock = threading.Lock()
        aborted = threading.Event()

        def fetch_part(start_b: int, end_b: int) -> bool:
            if aborted.is_set():
                return False
            with self._load_lock:
                if gen != self._load_gen:
                    aborted.set()
                    return False
            h = dict(req_headers)
            h["Range"] = f"bytes={start_b}-{end_b}"
            req = urllib.request.Request(url, headers=h)
            try:
                with urllib.request.urlopen(req, timeout=10.0) as resp:
                    status = getattr(resp, "status", 200) or 200
                    ct = str(resp.headers.get("Content-Type") or "").lower()
                    if status != 206 or "text/html" in ct:
                        aborted.set()
                        return False
                    pos = start_b
                    remaining = end_b - start_b + 1
                    while remaining > 0:
                        if aborted.is_set():
                            return False
                        with self._load_lock:
                            if gen != self._load_gen:
                                aborted.set()
                                return False
                        chunk = resp.read(min(65536, remaining))
                        if not chunk:
                            break
                        with write_lock:
                            with open(tmp_path, "r+b") as wf:
                                wf.seek(pos)
                                wf.write(chunk)
                        pos += len(chunk)
                        remaining -= len(chunk)
                    return remaining == 0
            except Exception:
                aborted.set()
                return False

        with ThreadPoolExecutor(max_workers=len(ranges)) as pool:
            futs = [pool.submit(fetch_part, s, e) for s, e in ranges]
            results = [f.result() for f in futs]
        if all(results) and not aborted.is_set():
            return True
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False

    def play_url(
        self,
        url: str,
        title: str = "",
        headers: dict[str, str] | None = None,
        expected_duration: float = 0.0,
        total_bytes: int = 0,
        content_type: str = "",
        cache_key: str = "",
        on_mismatch=None,
    ) -> None:
        with self._load_lock:
            self._load_gen += 1
            gen = self._load_gen

        def _download_and_queue():
            try:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
                ext = _guess_audio_ext(url, content_type)
                stable_key = (cache_key or url).encode("utf-8")
                digest = hashlib.sha1(stable_key).hexdigest()[:16]
                target = self._cache_dir / f"track_{digest}{ext}"
                if target.is_file() and target.stat().st_size >= 32768:
                    try:
                        os.utime(target, None)
                    except OSError:
                        pass
                    with self._load_lock:
                        if gen != self._load_gen:
                            return
                    self._cmd_q.put(("play_file", gen, str(target), title or "歌曲", float(expected_duration or 0.0), on_mismatch))
                    return

                req_headers = {"User-Agent": _USER_AGENT}
                if headers:
                    req_headers.update(headers)
                tmp = target.with_suffix(f".{gen}.tmp")

                downloaded = False
                if int(total_bytes or 0) >= 512 * 1024:
                    downloaded = self._download_parallel_ranges(url, req_headers, int(total_bytes), tmp, gen, workers=4)

                if not downloaded:
                    with self._load_lock:
                        if gen != self._load_gen:
                            return
                    req = urllib.request.Request(url, headers=req_headers)
                    with urllib.request.urlopen(req, timeout=12.0) as resp:
                        ct = str(resp.headers.get("Content-Type") or content_type)
                        if "text/html" in ct.lower():
                            raise RuntimeError("播放链接返回了网页而不是音频流（可能受版权或防盗链限制）")
                        real_ext = _guess_audio_ext(resp.geturl() or url, ct)
                        if real_ext != ext:
                            ext = real_ext
                            target = self._cache_dir / f"track_{digest}{ext}"
                        total = 0
                        with open(tmp, "wb") as f:
                            while True:
                                with self._load_lock:
                                    if gen != self._load_gen:
                                        tmp.unlink(missing_ok=True)
                                        return
                                chunk = resp.read(65536)
                                if not chunk:
                                    break
                                f.write(chunk)
                                total += len(chunk)
                        if total < 2048:
                            tmp.unlink(missing_ok=True)
                            raise RuntimeError("下载到的音频文件过小，无法播放")

                with self._load_lock:
                    if gen != self._load_gen:
                        tmp.unlink(missing_ok=True)
                        return
                os.replace(tmp, target)
                self._prune_cache()
                self._cmd_q.put(("play_file", gen, str(target), title or "歌曲", float(expected_duration or 0.0), on_mismatch))
            except Exception as exc:
                with self._load_lock:
                    if gen != self._load_gen:
                        return
                self._emit_state("error", f"拉取伴奏音频失败：{exc}", ok=False)

        threading.Thread(target=_download_and_queue, name="AccDownloader", daemon=True).start()

    def pause(self) -> None:
        self._cmd_q.put(("pause",))

    def resume(self) -> None:
        self._cmd_q.put(("resume",))

    def toggle_pause(self) -> None:
        self._cmd_q.put(("toggle_pause",))

    def stop(self) -> None:
        with self._load_lock:
            self._load_gen += 1
        self._cmd_q.put(("stop", False))

    def stop_silent(self) -> None:
        """切歌时立即静默停掉上一首，防止旧歌时间轴在加载新歌期间串台。"""
        with self._load_lock:
            self._load_gen += 1
        self._cmd_q.put(("stop", True))

    def seek(self, seconds: float) -> None:
        self._cmd_q.put(("seek", max(0.0, float(seconds))))

    def seek_relative(self, delta_seconds: float) -> None:
        self._cmd_q.put(("seek_rel", float(delta_seconds)))

    def get_status(self) -> dict:
        pos = self._av_session.position if (self._backend == "av" and self._av_session is not None) else self._position
        return {
            "opened": self._opened,
            "playing": self.is_playing,
            "paused": self._paused,
            "position": round(pos, 3),
            "duration": round(self._duration, 3),
            "title": self._title,
            "volume": self._volume,
            "backend": self._backend,
        }

    def set_volume(self, percent: int) -> None:
        self._cmd_q.put(("volume", max(0, min(100, int(percent)))))

    def close(self) -> None:
        self.stop()
        self._stop_event.set()
        self._cmd_q.put(("shutdown",))

    def _close_active(self) -> None:
        sess, self._av_session = self._av_session, None
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass
        if self._opened and self._backend == "mci":
            _mci_send(f"stop {_MCI_ALIAS}")
            _mci_send(f"close {_MCI_ALIAS}")
        self._opened = False
        self._playing = False
        self._paused = False
        self._position = 0.0
        self._duration = 0.0
        self._backend = ""

    def _apply_volume_mci(self) -> None:
        if self._opened and self._backend == "mci":
            vol_1000 = int(self._volume * 10)
            _mci_send(f"setaudio {_MCI_ALIAS} volume to {vol_1000}")

    def _check_duration_mismatch(
        self,
        path_str: str,
        actual_dur: float,
        expected_duration: float,
        on_mismatch,
    ) -> bool:
        """实测时长硬核防串门禁：原曲 >= 60s 时，拦截试听片段及与预期偏差过大的错版/串歌手音频。"""
        if expected_duration >= 60.0 and actual_dur > 0.0:
            is_short_trial = actual_dur < 65.0
            # 同曲不同码率/封装时长误差通常在 1~3s 内；超过 6%（下限 8s、上限 15s）基本为串歌手/Live/DJ 错版
            max_diff = min(15.0, max(8.0, expected_duration * 0.06))
            is_wrong_ver = abs(actual_dur - expected_duration) > max_diff
            if is_short_trial or is_wrong_ver:
                try:
                    if Path(path_str).parent == self._cache_dir:
                        Path(path_str).unlink(missing_ok=True)
                except OSError:
                    pass
                if callable(on_mismatch):
                    threading.Thread(
                        target=on_mismatch, args=(actual_dur, expected_duration), daemon=True
                    ).start()
                    return True
                self._emit_state(
                    "error",
                    f"已拦截时长不匹配的音频（实测 {actual_dur:.0f} 秒，预期 {expected_duration:.0f} 秒，疑似试听或错版）",
                    ok=False,
                )
                return True
        return False

    def _handle_play_file(
        self,
        gen: int,
        file_path: str,
        title: str,
        expected_duration: float = 0.0,
        on_mismatch=None,
    ) -> None:
        with self._load_lock:
            if gen != self._load_gen:
                return
        self._close_active()
        path_str = os.path.abspath(file_path)
        if not os.path.isfile(path_str):
            self._emit_state("error", f"音频文件不存在：{path_str}", ok=False)
            return

        # 优先使用 PyAV + sounddevice 原生全格式流式直播（MP3/M4A/AAC/FLAC/OGG/OPUS/WAV/WMA 零转码毫秒起播）
        av_err = ""
        if _HAS_AV_ENGINE:
            sess = None
            try:
                sess = _AvStreamSession(path_str, lambda: self._volume)
                actual_dur = sess.duration
                if self._check_duration_mismatch(path_str, actual_dur, expected_duration, on_mismatch):
                    sess.close()
                    return
                with self._load_lock:
                    if gen != self._load_gen:
                        sess.close()
                        return
                sess.start()
                self._av_session = sess
                self._backend = "av"
                self._duration = actual_dur
                self._position = 0.0
                self._title = title
                self._opened = True
                self._playing = True
                self._paused = False
                self._emit_timeline(active=True, playing=True)
                self._emit_state("playing", f"正在播放《{self._title}》", ok=True)
                return
            except Exception as exc:
                av_err = str(exc)
                if sess is not None:
                    try:
                        sess.close()
                    except Exception:
                        pass

        # 无 PyAV 或音频输出设备异常时，平滑回退 Windows MCI（支持 WAV/MP3）
        _mci_send(f"close {_MCI_ALIAS}")
        ext = Path(path_str).suffix.lower()
        dev_type = "waveaudio" if ext == ".wav" else "mpegvideo"
        err, _ = _mci_send(f'open "{path_str}" type {dev_type} alias {_MCI_ALIAS}')
        if err != 0 and dev_type != "mpegvideo":
            err, _ = _mci_send(f'open "{path_str}" type mpegvideo alias {_MCI_ALIAS}')
        if err != 0:
            err, _ = _mci_send(f'open "{path_str}" alias {_MCI_ALIAS}')
        if err != 0:
            if callable(on_mismatch):
                try:
                    if Path(path_str).parent == self._cache_dir:
                        Path(path_str).unlink(missing_ok=True)
                except OSError:
                    pass
                threading.Thread(target=on_mismatch, args=(0.0, expected_duration), daemon=True).start()
                return
            detail = av_err or _mci_error_text(err)
            self._emit_state("error", f"无法打开音频文件（{detail}）", ok=False)
            return

        _mci_send(f"set {_MCI_ALIAS} time format milliseconds")
        err_len, len_str = _mci_send(f"status {_MCI_ALIAS} length")
        dur_ms = int(len_str) if (err_len == 0 and len_str.isdigit()) else 0
        actual_dur = dur_ms / 1000.0
        if self._check_duration_mismatch(path_str, actual_dur, expected_duration, on_mismatch):
            _mci_send(f"close {_MCI_ALIAS}")
            return

        self._backend = "mci"
        self._duration = actual_dur
        self._position = 0.0
        self._title = title
        self._opened = True
        self._apply_volume_mci()

        err_play, _ = _mci_send(f"play {_MCI_ALIAS}")
        if err_play != 0:
            self._close_active()
            self._emit_state("error", f"播放失败（{_mci_error_text(err_play)}）", ok=False)
            return

        self._playing = True
        self._paused = False
        self._emit_timeline(active=True, playing=True)
        self._emit_state("playing", f"正在播放《{self._title}》", ok=True)

    def _poll_status(self) -> None:
        if not self._opened:
            return
        if self._backend == "av" and self._av_session is not None:
            self._position = self._av_session.position
            if self._av_session.ended and self._playing and not self._paused:
                self._playing = False
                self._emit_timeline(active=False, playing=False)
                self._emit_state("ended", f"《{self._title}》已播放完毕", ok=True)
            elif self._playing:
                self._emit_timeline(active=True, playing=not self._paused)
            return

        err_pos, pos_str = _mci_send(f"status {_MCI_ALIAS} position")
        if err_pos == 0 and pos_str.isdigit():
            self._position = int(pos_str) / 1000.0
        err_mode, mode_str = _mci_send(f"status {_MCI_ALIAS} mode")
        mode = mode_str.lower() if err_mode == 0 else ""
        if mode == "playing":
            self._playing = True
            self._paused = False
            self._emit_timeline(active=True, playing=True)
        elif mode == "paused":
            self._playing = True
            self._paused = True
            self._emit_timeline(active=True, playing=False)
        elif mode == "stopped" and self._playing and not self._paused:
            self._playing = False
            self._emit_timeline(active=False, playing=False)
            self._emit_state("ended", f"《{self._title}》已播放完毕", ok=True)

    def _do_pause(self) -> None:
        if not (self._opened and self._playing and not self._paused):
            return
        if self._backend == "av" and self._av_session is not None:
            self._av_session.set_paused(True)
            self._position = self._av_session.position
        else:
            _mci_send(f"pause {_MCI_ALIAS}")
        self._paused = True
        self._emit_timeline(active=True, playing=False)
        self._emit_state("paused", f"已暂停播放《{self._title}》", ok=True)

    def _do_resume(self) -> None:
        if not (self._opened and self._paused):
            return
        if self._backend == "av" and self._av_session is not None:
            self._av_session.set_paused(False)
            self._position = self._av_session.position
        else:
            _mci_send(f"resume {_MCI_ALIAS}")
        self._paused = False
        self._playing = True
        self._emit_timeline(active=True, playing=True)
        self._emit_state("playing", f"已继续播放《{self._title}》", ok=True)

    def _do_seek(self, target: float, label: str = "已跳转到") -> None:
        if not self._opened:
            return
        target = max(0.0, float(target))
        if self._duration > 0.0:
            target = min(self._duration, target)
        if self._backend == "av" and self._av_session is not None:
            target = self._av_session.seek(target)
        else:
            ms = int(target * 1000)
            _mci_send(f"seek {_MCI_ALIAS} to {ms}")
            if self._playing and not self._paused:
                _mci_send(f"play {_MCI_ALIAS}")
        self._position = target
        self._emit_timeline(active=True, playing=self.is_playing)
        self._emit_state("seeked", f"{label} {target:.0f} 秒", ok=True)

    def _loop(self) -> None:
        last_poll = 0.0
        while not self._stop_event.is_set():
            try:
                cmd = self._cmd_q.get(timeout=0.15)
            except queue.Empty:
                cmd = None

            if cmd is not None:
                op = cmd[0]
                if op == "shutdown":
                    self._close_active()
                    return
                if op == "play_file":
                    self._handle_play_file(
                        cmd[1],
                        cmd[2],
                        cmd[3],
                        expected_duration=cmd[4] if len(cmd) > 4 else 0.0,
                        on_mismatch=cmd[5] if len(cmd) > 5 else None,
                    )
                elif op == "pause":
                    self._do_pause()
                elif op == "resume":
                    self._do_resume()
                elif op == "toggle_pause" and self._opened:
                    if self._paused:
                        self._do_resume()
                    elif self._playing:
                        self._do_pause()
                elif op == "stop":
                    silent = bool(cmd[1]) if len(cmd) > 1 else False
                    was_open = self._opened
                    self._close_active()
                    if was_open:
                        self._emit_timeline(active=False, playing=False)
                        if not silent:
                            self._emit_state("stopped", "已停止播放", ok=True)
                elif op == "seek" and self._opened:
                    self._do_seek(float(cmd[1]), label="已跳转到")
                elif op == "seek_rel" and self._opened:
                    if self._backend == "av" and self._av_session is not None:
                        cur = self._av_session.position
                    else:
                        err_pos, pos_str = _mci_send(f"status {_MCI_ALIAS} position")
                        cur = int(pos_str) / 1000.0 if (err_pos == 0 and pos_str.isdigit()) else self._position
                    delta = float(cmd[1])
                    self._do_seek(cur + delta, label=("快进到" if delta >= 0 else "快退到"))
                elif op == "volume":
                    self._volume = cmd[1]
                    self._apply_volume_mci()

            now = time.monotonic()
            if self._opened and (now - last_poll) >= 0.15:
                last_poll = now
                self._poll_status()
