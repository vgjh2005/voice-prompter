"""Voice Prompter 2.0 统一 Sidecar JSON-RPC 后台入口。

一个进程统一承接：
- 音频设备枚举（WASAPI + ASIO + 输出设备列表）与 ASIO 控制面板
- 实时采集 + 自适应 VAD + 本地 ASR（SenseVoice / Qwen3-ASR）
- 实话筒采集与识别预检
- 联网多源搜歌与 LRC 歌词拉取
- Windows SMTC 伴奏播放进度实时同步
- 模型校验、多线程下载与离线导入
- 运行环境依赖检查与安装
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

# 支持直接以脚本运行 `python sidecar/main.py`；顶层严格仅导入标准库，确保 0 依赖裸 Python 也能启动并安装依赖！
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR.parent))

from sidecar.asr import TextDeduplicator, create_asr, is_non_speech_hallucination
from sidecar.audio_player import BuiltinAccompanimentPlayer
from sidecar.config import DEFAULT_MODEL_DIR, HEARTBEAT_SECONDS, SAMPLE_RATE, STEP_SECONDS, WINDOW_SECONDS
from sidecar.downloader import ModelDownloader
from sidecar.lx_source import LxSourceManager, find_node_executable
from sidecar.lyrics_service import (
    build_lx_music_info,
    fast_bridge_candidates,
    fetch_lyrics_with_accompaniment_fallback,
    fetch_online_lyrics,
    normalize_sources,
    resolve_acr_matches_to_lyrics,
    resolve_direct_fallback_audio_url,
    search_online_lyrics,
)
from sidecar.models import ModelStore
from sidecar.protocol import EventWriter
from sidecar.runtime_manager import clear_wheel_cache, install_profile, plan_smart_deployment, runtime_status
from sidecar.smtc_sync import SmtcSyncWatcher


class SidecarServer:
    def __init__(self, writer: EventWriter):
        self.writer = writer
        self._lock = threading.RLock()
        self._shutdown = threading.Event()
        self._following = False
        self._paused = False
        self._session_id = 0
        self._sequence = 0
        self._microphone = "released"
        self._actual_tier = "low"
        self._language = "auto"
        self._language_profiles: dict[str, dict] = {}
        self._context_text = ""
        self._context_biasing = True
        self._filter_non_speech = True
        self._cpu_threads = 0

        self._asr = None
        self._asr_key: tuple[str, str] | None = None
        self._asr_lock = threading.Lock()
        self._stream = None
        self._buffer = None
        self._buffer_samples_written = 0
        self._buffer_lock = threading.Lock()
        self._dedup = TextDeduplicator()
        self._vad = None
        self._vad_mode = "adaptive"
        self._model_dir = DEFAULT_MODEL_DIR
        self._worker_thread: threading.Thread | None = None
        self._worker_stop = threading.Event()

        # 实话筒预检
        self._test_active = False
        self._test_samples: list = []
        self._test_stream = None
        self._test_lock = threading.Lock()
        self._test_config: dict = {}

        # 专用听唱搜歌录音流（整段录音 + 自动增益归一化 + 停顿自动提交/手动立即提交，绝不中途截断）
        self._sing_active = False
        self._sing_samples: list = []
        self._sing_stream = None
        self._sing_lock = threading.Lock()
        self._sing_config: dict = {}
        self._sing_req_id = 0
        self._sing_started_at = 0.0
        self._sing_first_voice_at = 0.0
        self._sing_last_voice_at = 0.0
        self._sing_noise_floor = 0.0015
        self._sing_peak = 0.0
        self._sing_heard_notified = False
        self._sing_monitor_stop = threading.Event()

        # 模型、运行库与离线打轴任务取消事件
        self._download_cancel = threading.Event()
        self._download_thread: threading.Thread | None = None
        self._runtime_cancel = threading.Event()
        self._deploy_cancel = threading.Event()
        self._deploy_lock = threading.Lock()
        self._align_cancel = threading.Event()
        self._align_lock = threading.Lock()

        # Windows SMTC 伴奏同步 & LX Music 自定义音源 + 内置伴奏播放器
        self._smtc = SmtcSyncWatcher(self._on_smtc_update)
        self._lx = LxSourceManager()
        self._play_acc_gen = 0
        self._play_acc_lock = threading.Lock()
        self._player = BuiltinAccompanimentPlayer(
            on_timeline=self._on_builtin_timeline,
            on_state=self._on_builtin_player_state,
        )

        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, name="SidecarHeartbeat", daemon=True)
        self._heartbeat_thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._shutdown.wait(HEARTBEAT_SECONDS):
            self.writer.send(
                "heartbeat",
                session=self._session_id,
                following=self._following,
                paused=self._paused,
                microphone=self._microphone,
                tier=self._actual_tier,
            )

    def _on_smtc_update(self, payload: dict) -> None:
        if self._player.is_active:
            return
        self.writer.send("mediaTimeline", session=self._session_id, **payload)

    def _on_builtin_timeline(self, payload: dict) -> None:
        self.writer.send("mediaTimeline", session=self._session_id, **payload)

    def _on_builtin_player_state(self, payload: dict) -> None:
        self.writer.send("accompanimentState", session=self._session_id, **payload)

    def _unload_asr(self) -> None:
        with self._asr_lock:
            if self._asr is not None:
                try:
                    self._asr.close()
                except Exception:
                    pass
                self._asr = None
                self._asr_key = None

    def _ensure_asr(self, tier_req: str, model_dir: str, compute_device: str = "auto"):
        # 严格串行化模型加载，防止两次快速触发并发调用 accelerate.dispatch_model 引发 meta tensor 崩溃！
        with self._asr_lock:
            store = ModelStore(model_dir or DEFAULT_MODEL_DIR)
            chosen_tier, path = store.choose_tier(tier_req or "auto")
            dev = str(compute_device or "auto").strip().lower()
            key = (chosen_tier, str(path), dev)
            if self._asr is not None and self._asr_key == key:
                return chosen_tier, self._asr
            if self._asr is not None:
                try:
                    self._asr.close()
                except Exception:
                    pass
                self._asr = None
                self._asr_key = None
            engine = create_asr(
                chosen_tier,
                path,
                threads=(self._cpu_threads or None),
                compute_device=dev,
                model_dir=store.root,
            )
            engine.warmup()
            self._asr = engine
            self._asr_key = key
            self._actual_tier = chosen_tier
            return chosen_tier, engine

    def _stop_following(self, notify: bool = True) -> None:
        self._worker_stop.set()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
        worker, self._worker_thread = self._worker_thread, None
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=2.0)
        self._following = False
        self._paused = False
        self._microphone = "released"
        with self._buffer_lock:
            self._buffer = None
        self._dedup.reset()
        if self._vad is not None:
            self._vad.reset()
        if notify:
            self.writer.send(
                "state", session=self._session_id,
                following=False, paused=False, microphone=self._microphone, tier=self._actual_tier,
            )

    def _get_vad(self, *, force_recreate: bool = False):
        if self._vad is None or force_recreate:
            from sidecar.vad import create_vad
            self._vad = create_vad(SAMPLE_RATE, mode=self._vad_mode, model_dir=self._model_dir)
        return self._vad

    def _start_following_async(self, session_id: int, cfg: dict) -> None:
        try:
            import numpy as np
            from sidecar.audio import open_capture_stream
            self._microphone = "loading"
            self.writer.send(
                "state", session=session_id,
                following=True, paused=False, microphone="loading", tier=self._actual_tier,
            )
            chosen_tier, _engine = self._ensure_asr(
                cfg.get("tier", "auto"),
                cfg.get("modelDirectory", DEFAULT_MODEL_DIR),
                cfg.get("computeDevice", "auto"),
            )
            if self._shutdown.is_set() or session_id != self._session_id:
                return
            self._language = cfg.get("language", "auto")
            if isinstance(cfg.get("languageProfiles"), dict):
                self._language_profiles = dict(cfg["languageProfiles"])
            self._model_dir = str(cfg.get("modelDirectory") or DEFAULT_MODEL_DIR)
            self._vad_mode = cfg.get("vadMode", "adaptive")
            self._context_text = str(cfg.get("context") or "")
            if "contextBiasing" in cfg:
                self._context_biasing = bool(cfg.get("contextBiasing"))
            if "filterNonSpeechEvents" in cfg:
                self._filter_non_speech = bool(cfg.get("filterNonSpeechEvents"))
            vad = self._get_vad(force_recreate=True)
            self._dedup.reset()
            vad.reset()
            with self._buffer_lock:
                self._buffer = np.zeros(0, dtype=np.float32)
                self._buffer_samples_written = 0

            def on_chunk(pcm) -> None:
                max_samples = int(SAMPLE_RATE * WINDOW_SECONDS)
                with self._buffer_lock:
                    merged = np.concatenate((self._buffer, pcm)) if (self._buffer is not None and self._buffer.size) else pcm
                    if merged.size > max_samples:
                        merged = merged[-max_samples:]
                    self._buffer = merged
                    self._buffer_samples_written += int(pcm.size)

            backend = cfg.get("audioBackend", "wasapi")
            device = cfg.get("asioDevice" if backend == "asio" else "wasapiDevice", "") or cfg.get("device", "")
            channel = int(cfg.get("asioChannel", 0) or 0)
            self._stream = open_capture_stream(backend=backend, device=device, asio_channel=channel, on_chunk=on_chunk)
            if session_id != self._session_id or self._shutdown.is_set():
                self._stop_following(notify=False)
                return
            self._following = True
            self._microphone = "capturing"
            self.writer.send(
                "state", session=session_id,
                following=True, paused=self._paused, microphone="capturing", tier=chosen_tier,
            )
            self._worker_stop.clear()
            self._worker_thread = threading.Thread(
                target=self._recognize_loop, args=(session_id,), name="SidecarASRWorker", daemon=True,
            )
            self._worker_thread.start()
        except Exception as exc:
            import traceback
            traceback.print_exc(file=sys.stderr)
            self._stop_following(notify=False)
            code = "noModel" if "未找到可用的本地识别模型" in str(exc) else "startFailed"
            self.writer.send("error", session=session_id, code=code, fatal=True, message=str(exc))

    def _recognize_loop(self, session_id: int) -> None:
        from sidecar.vad import normalize_gain_for_asr, trim_leading_silence_for_streaming
        min_samples = int(SAMPLE_RATE * 0.35)
        min_new_samples = int(SAMPLE_RATE * 0.10)
        vad = self._get_vad()
        last_written = 0
        last_voice_at = time.monotonic()
        dedup_cleared_on_silence = False
        next_deadline = time.monotonic() + STEP_SECONDS
        while not self._worker_stop.is_set() and not self._shutdown.is_set() and session_id == self._session_id:
            wait_s = next_deadline - time.monotonic()
            if wait_s > 0:
                if self._worker_stop.wait(wait_s):
                    break
            if self._worker_stop.is_set() or session_id != self._session_id:
                break
            with self._buffer_lock:
                if self._buffer is None or self._buffer.size < min_samples:
                    next_deadline = time.monotonic() + 0.08
                    continue
                written = self._buffer_samples_written
                if written - last_written < min_new_samples:
                    next_deadline = time.monotonic() + 0.06
                    continue
                window = self._buffer.copy()
                last_written = written
            if not vad.is_voice_active(window[-int(SAMPLE_RATE * 0.45):]):
                if not dedup_cleared_on_silence and (time.monotonic() - last_voice_at) >= 0.75:
                    self._dedup.reset()
                    keep_tail = int(SAMPLE_RATE * 0.15)
                    with self._buffer_lock:
                        if self._buffer is not None and self._buffer.size > keep_tail:
                            self._buffer = self._buffer[-keep_tail:]
                    dedup_cleared_on_silence = True
                next_deadline = time.monotonic() + 0.12
                continue
            last_voice_at = time.monotonic()
            dedup_cleared_on_silence = False
            asr = self._asr
            if asr is None:
                break
            ctx = self._context_text if self._context_biasing else ""
            active_window = trim_leading_silence_for_streaming(window, sample_rate=SAMPLE_RATE, min_keep_seconds=0.65)
            t0 = time.monotonic()
            try:
                result = asr.transcribe(
                    normalize_gain_for_asr(active_window),
                    language=self._language,
                    context=ctx,
                    language_profiles=self._language_profiles,
                )
            except Exception as exc:
                self.writer.send("error", session=session_id, code="asr", fatal=False, message=f"识别异常：{exc}")
                next_deadline = time.monotonic() + STEP_SECONDS
                continue
            elapsed = time.monotonic() - t0
            # 基于截止时间的极速节奏调度：SenseVoice (~0.1s) 跑 ~5.5 次/秒，Qwen GPU (~0.3s) 跑 ~3 次/秒，
            # FireRed CPU 自适应留出冷却余量避免 CPU 长期满载积压。
            if self._actual_tier == "low":
                target_step = STEP_SECONDS
            elif self._actual_tier == "firered":
                target_step = min(1.0, max(0.35, elapsed * 1.25))
            else:
                target_step = max(0.30, elapsed + 0.04)
            next_deadline = max(time.monotonic() + 0.04, t0 + target_step)
            if self._filter_non_speech and is_non_speech_hallucination(result):
                continue
            if not result.text:
                continue
            new_text = self._dedup.merge(result.text)
            if not new_text:
                continue
            self._sequence += 1
            self.writer.send(
                "final",
                session=session_id,
                sequence=self._sequence,
                text=new_text,
                language=result.language,
                event=result.event,
                emotion=result.emotion,
            )

    def _start_input_test(self, cfg: dict, request_id: int) -> None:
        self._stop_input_test(run_asr=False, request_id=0)
        if self._following:
            self.writer.send("error", request_id=request_id, code="busy", message="正在跟随中，请先停止跟随再进行话筒预检")
            return
        self._test_config = dict(cfg)
        with self._test_lock:
            self._test_samples.clear()
            self._test_active = True

        def setup():
            try:
                import numpy as np
                from sidecar.audio import open_capture_stream
                self.writer.send("inputTestStage", request_id=request_id, stage="loading", message="正在准备识别引擎…")
                self._ensure_asr(
                    cfg.get("tier", "auto"),
                    cfg.get("modelDirectory", DEFAULT_MODEL_DIR),
                    cfg.get("computeDevice", "auto"),
                )
                if not self._test_active:
                    return
                backend = cfg.get("audioBackend", "wasapi")
                device = cfg.get("asioDevice" if backend == "asio" else "wasapiDevice", "")
                channel = int(cfg.get("asioChannel", 0) or 0)

                def on_chunk(pcm):
                    if not self._test_active:
                        return
                    with self._test_lock:
                        self._test_samples.append(pcm.copy())
                    rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
                    peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
                    self.writer.send("inputLevel", rms=round(rms, 4), peak=round(peak, 4))

                self._test_stream = open_capture_stream(backend=backend, device=device, asio_channel=channel, on_chunk=on_chunk)
                self.writer.send("inputTestStage", request_id=request_id, stage="streaming", message="模型就绪，正在采集，请说话或轻唱几句…")
            except Exception as exc:
                with self._test_lock:
                    self._test_active = False
                self.writer.send("error", request_id=request_id, code="inputTest", message=str(exc))

        threading.Thread(target=setup, name="SidecarInputTestStart", daemon=True).start()

    def _stop_input_test(self, run_asr: bool = True, request_id: int = 0) -> None:
        with self._test_lock:
            was_active = self._test_active
            self._test_active = False
            chunks = list(self._test_samples)
            self._test_samples.clear()
        stream, self._test_stream = self._test_stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
        if not run_asr or not was_active:
            return

        def finish():
            try:
                import numpy as np
                self.writer.send("inputTestStage", request_id=request_id, stage="recognizing", message="正在识别刚才采集的语音…")
                if not chunks:
                    self.writer.send("inputTestResult", request_id=request_id, ok=False, rms=0.0, peak=0.0, text="", message="未采集到有效音频")
                    return
                pcm = np.concatenate(chunks)
                rms = float(np.sqrt(np.mean(pcm * pcm)))
                peak = float(np.max(np.abs(pcm)))
                res = self._asr.transcribe(
                    pcm,
                    language=self._test_config.get("language", "auto"),
                    language_profiles=self._test_config.get("languageProfiles") or self._language_profiles,
                ) if self._asr else None
                text = res.text if res else ""
                lang = res.language if res else "unknown"
                msg = f"采集与识别成功（识别文本：{text}）" if text else "已采集到音频，但未识别出清晰文字，请检查话筒距离或音量"
                self.writer.send(
                    "inputTestResult", request_id=request_id, ok=True,
                    rms=round(rms, 4), peak=round(peak, 4), text=text, language=lang, message=msg,
                )
            except Exception as exc:
                self.writer.send("inputTestResult", request_id=request_id, ok=False, rms=0.0, peak=0.0, text="", message=f"识别失败：{exc}")

        threading.Thread(target=finish, name="SidecarInputTestFinish", daemon=True).start()

    # ---------- 专用听唱搜歌录音与整段识别 ----------
    def _start_sing_search(self, cfg: dict, request_id: int) -> None:
        self._stop_sing_search(run_asr=False, request_id=0)
        self._stop_input_test(run_asr=False, request_id=0)
        self._stop_following(notify=False)
        self._sing_config = dict(cfg)
        self._sing_req_id = request_id
        with self._sing_lock:
            self._sing_samples.clear()
            self._sing_active = True
            self._sing_started_at = 0.0
            self._sing_first_voice_at = 0.0
            self._sing_last_voice_at = 0.0
            self._sing_noise_floor = 0.0015
            self._sing_peak = 0.0
            self._sing_heard_notified = False
        self._sing_monitor_stop.clear()

        def setup():
            try:
                import numpy as np
                from sidecar.audio import open_capture_stream
                tier_req = str(cfg.get("tier", "auto") or "auto")
                need_cold = self._asr is None or (self._asr_key is not None and tier_req != "auto" and self._asr_key[0] != tier_req)
                load_msg = (
                    "正在首次加载高精度或中档模型（约需 15～25 秒，请稍候，后续再搜将秒开）…"
                    if (need_cold and tier_req in {"high", "medium", "auto"})
                    else "正在准备识别模型…"
                )
                self.writer.send("singSearchStage", request_id=request_id, stage="loading", message=load_msg, slow=bool(need_cold and tier_req in {"high", "medium", "auto"}))
                self._ensure_asr(tier_req, cfg.get("modelDirectory", DEFAULT_MODEL_DIR), cfg.get("computeDevice", "auto"))
                if not self._sing_active:
                    return
                backend = cfg.get("audioBackend", "wasapi")
                device = cfg.get("asioDevice" if backend == "asio" else "wasapiDevice", "")
                channel = int(cfg.get("asioChannel", 0) or 0)

                def on_chunk(pcm):
                    if not self._sing_active or pcm.size == 0:
                        return
                    now = time.monotonic()
                    rms = float(np.sqrt(np.mean(pcm * pcm)))
                    peak = float(np.max(np.abs(pcm)))
                    notify_heard = False
                    with self._sing_lock:
                        if not self._sing_active:
                            return
                        self._sing_samples.append(pcm.copy())
                        if peak > self._sing_peak:
                            self._sing_peak = peak
                        elapsed = now - self._sing_started_at
                        # 前 0.35 秒采集环境底噪基线，之后自适应判定何时开始唱歌和何时唱完停顿！
                        if elapsed < 0.35:
                            self._sing_noise_floor = max(0.0008, self._sing_noise_floor * 0.6 + rms * 0.4)
                        else:
                            voice_thr = max(0.0022, self._sing_noise_floor * 2.2)
                            if rms >= voice_thr or peak >= max(0.008, self._sing_noise_floor * 4.5):
                                if not self._sing_first_voice_at:
                                    self._sing_first_voice_at = now
                                self._sing_last_voice_at = now
                                if not self._sing_heard_notified:
                                    self._sing_heard_notified = True
                                    notify_heard = True
                    if notify_heard:
                        self.writer.send(
                            "singSearchStage", request_id=request_id, stage="hearing",
                            message="已听到你的歌声，请唱完这 1～2 句后停顿 2 秒自动搜歌，或再按一次 F 立即提交。",
                            peak=round(peak, 4),
                        )

                self._sing_started_at = time.monotonic()
                self._sing_stream = open_capture_stream(backend=backend, device=device, asio_channel=channel, on_chunk=on_chunk)
                self._microphone = "capturing"
                self.writer.send(
                    "singSearchStage", request_id=request_id, stage="listening",
                    message="麦克风已就绪，请唱 1～2 句歌词；唱完停顿 2 秒自动搜歌，或再按一次 F 立即提交。",
                )
                threading.Thread(target=self._sing_monitor_loop, args=(request_id,), name="SidecarSingMonitor", daemon=True).start()
            except Exception as exc:
                import traceback
                traceback.print_exc(file=sys.stderr)
                with self._sing_lock:
                    self._sing_active = False
                self._microphone = "released"
                self.writer.send("singSearchResult", request_id=request_id, ok=False, text="", peak=0.0, message=f"听唱搜歌启动失败：{exc}")

        threading.Thread(target=setup, name="SidecarSingStart", daemon=True).start()

    def _sing_monitor_loop(self, request_id: int) -> None:
        while not self._sing_monitor_stop.wait(0.25):
            now = time.monotonic()
            should_finish = False
            with self._sing_lock:
                if not self._sing_active or request_id != self._sing_req_id:
                    return
                total_elapsed = now - self._sing_started_at
                # 1. 检测到人声后，至少唱了 1.2 秒且停顿满 2.2 秒 -> 自动结束并提交整段识别！
                if self._sing_first_voice_at and self._sing_last_voice_at:
                    sung_span = self._sing_last_voice_at - self._sing_first_voice_at
                    silence = now - self._sing_last_voice_at
                    if sung_span >= 1.0 and silence >= 2.2:
                        should_finish = True
                # 2. 最长录音保护：20 秒自动提交
                if total_elapsed >= 20.0:
                    should_finish = True
            if should_finish:
                self._stop_sing_search(run_asr=True, request_id=request_id)
                return

    def _stop_sing_search(self, run_asr: bool = True, request_id: int = 0) -> None:
        self._sing_monitor_stop.set()
        with self._sing_lock:
            was_active = self._sing_active
            self._sing_active = False
            chunks = list(self._sing_samples)
            self._sing_samples.clear()
            peak_seen = self._sing_peak
            active_req = request_id or self._sing_req_id
        stream, self._sing_stream = self._sing_stream, None
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
        self._microphone = "released"
        if not run_asr or not was_active:
            return

        def finish():
            try:
                import numpy as np
                from sidecar.acrcloud import identify_audio
                from sidecar.vad import prepare_singing_clip_for_asr
                self.writer.send("singSearchStage", request_id=active_req, stage="recognizing", message="录音结束，正在识别你刚才唱的歌词…")
                if not chunks:
                    self.writer.send(
                        "singSearchResult", request_id=active_req, ok=False, text="", peak=0.0,
                        message="没有采集到麦克风音频，请检查设置中的音频接口或 ASIO 通道。",
                    )
                    return
                pcm = np.concatenate(chunks)
                peak = float(np.max(np.abs(pcm))) if pcm.size else peak_seen
                if peak < 0.0012:
                    self.writer.send(
                        "singSearchResult", request_id=active_req, ok=False, text="", peak=round(peak, 5),
                        message=f"没有检测到有效人声（音量峰值 {peak:.4f}），请检查话筒是否静音、增益或 ASIO 输入通道是否正确。",
                    )
                    return
                norm_pcm = prepare_singing_clip_for_asr(pcm, sample_rate=SAMPLE_RATE)
                req_lang = self._sing_config.get("language", "auto")
                target_dur = float(self._sing_config.get("mediaDuration") or 0.0)
                acr_host = str(self._sing_config.get("acrHost") or "").strip()
                acr_key = str(self._sing_config.get("acrAccessKey") or "").strip()
                acr_secret = str(self._sing_config.get("acrAccessSecret") or "").strip()
                has_acr = bool(acr_host and acr_key and acr_secret)

                # 并行执行：① 本地 ASR 歌词识别；② 若配置了 ACRCloud，则同步执行“伴奏指纹 + 纯哼唱识别”！
                from concurrent.futures import ThreadPoolExecutor
                asr_lang = "zh" if (req_lang == "auto" and self._actual_tier == "low") else req_lang

                def run_asr():
                    return self._asr.transcribe(
                        norm_pcm,
                        language=asr_lang,
                        language_profiles=self._sing_config.get("languageProfiles") or self._language_profiles,
                    ) if self._asr else None

                def run_acr():
                    if not has_acr:
                        return [], ""
                    return identify_audio(
                        norm_pcm, host=acr_host, access_key=acr_key, access_secret=acr_secret,
                        sample_rate=SAMPLE_RATE,
                    )

                with ThreadPoolExecutor(max_workers=2) as pool:
                    fut_asr = pool.submit(run_asr)
                    fut_acr = pool.submit(run_acr)
                    res = fut_asr.result()
                    acr_matches, acr_err = fut_acr.result()

                text = (res.text if res else "").strip()
                if not text and not acr_matches:
                    hint = f"（ACRCloud：{acr_err}）" if acr_err else ""
                    self.writer.send(
                        "singSearchResult", request_id=active_req, ok=False, text="", peak=round(peak, 4),
                        message=f"听到了声音（峰值 {peak:.3f}），但未能识别出歌词或旋律{hint}，请贴近话筒再唱或哼一段再试。",
                    )
                    return

                stage_label = (
                    f"识别到歌词「{text}」" + ("并命中旋律识曲" if acr_matches else "")
                    if text
                    else f"旋律/哼唱命中《{acr_matches[0].title}》"
                )
                self.writer.send(
                    "singSearchStage", request_id=active_req, stage="searching",
                    text=text or acr_matches[0].title, message=f"{stage_label}，正在拉取并校对 LRC 歌词…",
                )

                allow_online = bool(self._sing_config.get("allowOnlineLyrics", True))
                acr_items = resolve_acr_matches_to_lyrics(acr_matches, target_duration=target_dur, limit=5) if (allow_online and acr_matches) else []
                asr_items = []
                if allow_online and text:
                    search_lang = "yue" if (res and res.language == "yue") or req_lang == "yue" else "zh"
                    asr_items = search_online_lyrics(text, limit=6, language=search_lang, target_duration=target_dur)

                merged: list[dict] = []
                seen: set[tuple[str, str]] = set()
                for item in (*acr_items, *asr_items):
                    key = (str(item.get("title", "")).lower(), str(item.get("artist", "")).lower())
                    if key not in seen:
                        seen.add(key)
                        merged.append(item)
                display_query = text or (f"哼唱/识曲：{acr_matches[0].title}" if acr_matches else "")
                self.writer.send(
                    "singSearchResult", request_id=active_req, ok=True,
                    text=display_query, peak=round(peak, 4), items=merged[:6], message="搜索完成",
                )
            except Exception as exc:
                import traceback
                traceback.print_exc(file=sys.stderr)
                self.writer.send(
                    "singSearchResult", request_id=active_req, ok=False, text="", peak=round(peak_seen, 4),
                    message=f"听唱识别或搜歌出错：{exc}",
                )

        threading.Thread(target=finish, name="SidecarSingFinish", daemon=True).start()

    def handle(self, cmd: dict) -> bool:
        action = str(cmd.get("type", ""))
        session = int(cmd.get("session", 0) or 0)
        req_id = int(cmd.get("requestId", 0) or 0)

        if action == "shutdown":
            self._shutdown.set()
            self._align_cancel.set()
            self._smtc.stop()
            self._player.close()
            self._lx.close()
            self._stop_sing_search(run_asr=False)
            self._stop_input_test(run_asr=False)
            self._stop_following(notify=False)
            if self._asr is not None:
                try:
                    self._asr.close()
                except Exception:
                    pass
            return False

        if action == "startSingSearch":
            self._start_sing_search(cmd.get("config") or {}, req_id)
            return True

        if action == "stopSingSearch":
            self._stop_sing_search(run_asr=bool(cmd.get("submit", True)), request_id=req_id)
            return True

        if action == "preloadModel":
            cfg = cmd.get("config") or {}
            def work():
                try:
                    if self._following or self._sing_active or self._test_active or self._shutdown.is_set():
                        return
                    tier_req = str(cfg.get("tier", "auto") or "auto")
                    model_dir = str(cfg.get("modelDirectory") or DEFAULT_MODEL_DIR)
                    self._model_dir = model_dir
                    if cfg.get("vadMode"):
                        self._vad_mode = str(cfg["vadMode"])
                    t0 = time.monotonic()
                    chosen_tier, _engine = self._ensure_asr(tier_req, model_dir, str(cfg.get("computeDevice") or "auto"))
                    self._get_vad(force_recreate=False)
                    self.writer.send(
                        "modelPreloaded",
                        request_id=req_id,
                        ok=True,
                        tier=chosen_tier,
                        seconds=round(time.monotonic() - t0, 2),
                    )
                except Exception as exc:
                    self.writer.send("modelPreloaded", request_id=req_id, ok=False, message=str(exc))
            threading.Thread(target=work, name="SidecarPreload", daemon=True).start()
            return True

        if action == "unloadModel":
            self._stop_input_test(run_asr=False)
            self._stop_following(notify=False)
            self._unload_asr()
            self.writer.send("modelUnloaded", request_id=req_id, ok=True)
            return True

        if action == "start":
            self._stop_input_test(run_asr=False)
            self._stop_following(notify=False)
            self._session_id = session
            self._sequence = 0
            self._paused = False
            cfg = cmd.get("config") or {}
            threading.Thread(target=self._start_following_async, args=(session, cfg), daemon=True).start()
            return True

        if action == "stop":
            self._stop_following(notify=True)
            return True

        if action == "pause":
            self._paused = bool(cmd.get("paused", False))
            self.writer.send(
                "state", session=self._session_id,
                following=self._following, paused=self._paused, microphone=self._microphone, tier=self._actual_tier,
            )
            return True

        if action == "updateContext":
            self._context_text = str(cmd.get("context") or "")
            return True

        if action == "resetDedup":
            self._dedup.reset()
            if bool(cmd.get("clearBuffer", False)):
                import numpy as np
                with self._buffer_lock:
                    self._buffer = np.zeros(0, dtype=np.float32)
            return True

        if action == "configure":
            cfg = cmd.get("config") or {}
            if "language" in cfg:
                self._language = str(cfg["language"] or "auto")
            if isinstance(cfg.get("languageProfiles"), dict):
                self._language_profiles = dict(cfg["languageProfiles"])
            if "modelDirectory" in cfg and cfg["modelDirectory"]:
                self._model_dir = str(cfg["modelDirectory"])
            if "vadMode" in cfg:
                self._vad_mode = str(cfg["vadMode"])
                self._vad = None
                self._get_vad(force_recreate=True)
            if "context" in cfg:
                self._context_text = str(cfg["context"] or "")
            if "contextBiasing" in cfg:
                self._context_biasing = bool(cfg["contextBiasing"])
            if "filterNonSpeechEvents" in cfg:
                self._filter_non_speech = bool(cfg["filterNonSpeechEvents"])
            return True

        if action == "listDevices":
            backend = str(cmd.get("backend", "wasapi"))
            def work():
                try:
                    from sidecar.audio import list_devices, list_output_devices
                    devs = list_output_devices() if backend == "output" else list_devices(backend)
                    self.writer.send("devices", request_id=req_id, backend=backend, devices=devs, error="")
                except Exception as exc:
                    self.writer.send("devices", request_id=req_id, backend=backend, devices=[], error=str(exc))
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "openAsioControlPanel":
            device_id = str(cmd.get("device", ""))
            def work():
                try:
                    from sidecar.asio_backend import open_asio_control_panel
                    msg = open_asio_control_panel(device_id)
                    self.writer.send("audioControlPanel", request_id=req_id, ok=True, message=msg)
                except Exception as exc:
                    self.writer.send("audioControlPanel", request_id=req_id, ok=False, message=str(exc))
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "startInputTest":
            self._start_input_test(cmd.get("config") or {}, req_id)
            return True

        if action == "stopInputTest":
            self._stop_input_test(run_asr=True, request_id=req_id)
            return True

        if action == "searchLyrics":
            query = str(cmd.get("query", "")).strip()
            limit = int(cmd.get("limit", 6) or 6)
            target_dur = float(cmd.get("mediaDuration") or 0.0)
            accompaniment_only = bool(cmd.get("accompanimentOnly", False))
            sources = cmd.get("sources")
            if isinstance(sources, str):
                sources = [s.strip() for s in sources.split(",") if s.strip()]
            elif not isinstance(sources, list):
                sources = None
            def work():
                try:
                    items = search_online_lyrics(
                        query,
                        limit=limit,
                        target_duration=target_dur,
                        sources=sources,
                        accompaniment_only=accompaniment_only,
                    )
                    self.writer.send("lyricsSearchResult", request_id=req_id, query=query, items=items, error="")
                except Exception as exc:
                    self.writer.send("lyricsSearchResult", request_id=req_id, query=query, items=[], error=str(exc))
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "fetchLyrics":
            song_id = str(cmd.get("songId", ""))
            title = str(cmd.get("title", ""))
            artist = str(cmd.get("artist", ""))
            existing = str(cmd.get("lyricsText", ""))
            pref_raw = str(cmd.get("preferredPlatform") or "").strip()
            locked_sources = normalize_sources([pref_raw]) if pref_raw else None
            def work():
                try:
                    eff_sid = song_id
                    # 若用户指定了单一平台，严格仅从该平台拉取歌词（即使选中的条目原属于其他平台）
                    if locked_sources and not song_id.startswith(f"{locked_sources[0]}:"):
                        eff_sid = ""
                    lrc = fetch_lyrics_with_accompaniment_fallback(
                        eff_sid, title=title, artist=artist, existing_lyrics=existing, sources=locked_sources,
                    )
                    if not lrc:
                        if locked_sources:
                            plat, minfo = build_lx_music_info(
                                eff_sid or f"{locked_sources[0]}:", title, artist
                            )
                        else:
                            plat, minfo = build_lx_music_info(song_id, title, artist)
                        lx_res = self._lx.resolve_lyric(plat, minfo)
                        if lx_res.get("ok") and lx_res.get("lyric"):
                            lrc = str(lx_res["lyric"])
                    self.writer.send(
                        "lyricsFetched", request_id=req_id,
                        songId=song_id, title=title, artist=artist,
                        lyricsText=lrc, ok=bool(lrc),
                        error="" if lrc else "未能从该源拉取到歌词内容",
                    )
                except Exception as exc:
                    self.writer.send(
                        "lyricsFetched", request_id=req_id,
                        songId=song_id, title=title, artist=artist,
                        lyricsText="", ok=False, error=str(exc),
                    )
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "lxListSources":
            def work():
                try:
                    self.writer.send(
                        "lxSources",
                        request_id=req_id,
                        ok=True,
                        sources=self._lx.list_sources(),
                        trackedRepos=self._lx.get_tracked_repos(),
                        nodeAvailable=bool(find_node_executable()),
                    )
                except Exception as exc:
                    self.writer.send("lxSources", request_id=req_id, ok=False, sources=[], error=str(exc))
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "lxSyncRepo":
            repo_url = str(cmd.get("repoUrl", "")).strip()
            def work():
                try:
                    res = self._lx.sync_repo(
                        repo_url,
                        on_progress=lambda msg: self.writer.send("lxRepoProgress", request_id=req_id, message=msg),
                    )
                    self.writer.send(
                        "lxRepoSynced",
                        request_id=req_id,
                        ok=bool(res.get("ok")),
                        message=str(res.get("message") or ""),
                        sources=res.get("sources") or self._lx.list_sources(),
                        trackedRepos=self._lx.get_tracked_repos(),
                    )
                except Exception as exc:
                    self.writer.send(
                        "lxRepoSynced",
                        request_id=req_id,
                        ok=False,
                        message=f"追踪同步仓库失败：{exc}",
                        sources=self._lx.list_sources(),
                        trackedRepos=self._lx.get_tracked_repos(),
                    )
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "lxUpdateAll":
            def work():
                try:
                    res = self._lx.update_all(
                        on_progress=lambda msg: self.writer.send("lxRepoProgress", request_id=req_id, message=msg),
                    )
                    self.writer.send(
                        "lxRepoSynced",
                        request_id=req_id,
                        ok=bool(res.get("ok")),
                        message=str(res.get("message") or ""),
                        sources=res.get("sources") or self._lx.list_sources(),
                        trackedRepos=self._lx.get_tracked_repos(),
                    )
                except Exception as exc:
                    self.writer.send(
                        "lxRepoSynced",
                        request_id=req_id,
                        ok=False,
                        message=f"检查全部更新失败：{exc}",
                        sources=self._lx.list_sources(),
                        trackedRepos=self._lx.get_tracked_repos(),
                    )
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "lxImportFile":
            file_path = str(cmd.get("filePath", "")).strip()
            update_url = str(cmd.get("updateUrl", "")).strip()
            def work():
                try:
                    entry = self._lx.import_file(file_path, update_url=update_url)
                    ok = bool(entry.get("init_ok"))
                    msg = (
                        f"已导入并启用 LX 音源「{entry['name']}」（版本 {entry['version']}）"
                        if ok else f"已导入「{entry['name']}」，但初始化校验失败：{entry.get('last_error') or '未知错误'}"
                    )
                    self.writer.send(
                        "lxSourceResult", request_id=req_id, action="importFile",
                        ok=ok, message=msg, entry=entry, sources=self._lx.list_sources(),
                    )
                except Exception as exc:
                    self.writer.send(
                        "lxSourceResult", request_id=req_id, action="importFile",
                        ok=False, message=f"导入音源文件失败：{exc}", sources=self._lx.list_sources(),
                    )
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "lxImportUrl":
            url = str(cmd.get("url", "")).strip()
            def work():
                try:
                    entry = self._lx.import_url(url)
                    ok = bool(entry.get("init_ok"))
                    msg = (
                        f"已从在线地址导入 LX 音源「{entry['name']}」（版本 {entry['version']}）"
                        if ok else f"已下载「{entry['name']}」，但初始化校验失败：{entry.get('last_error') or '未知错误'}"
                    )
                    self.writer.send(
                        "lxSourceResult", request_id=req_id, action="importUrl",
                        ok=ok, message=msg, entry=entry, sources=self._lx.list_sources(),
                    )
                except Exception as exc:
                    self.writer.send(
                        "lxSourceResult", request_id=req_id, action="importUrl",
                        ok=False, message=f"在线导入音源失败：{exc}", sources=self._lx.list_sources(),
                    )
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "lxUpdateSource":
            source_id = str(cmd.get("sourceId", "")).strip()
            def work():
                try:
                    entry = self._lx.update_source(source_id)
                    ok = bool(entry.get("init_ok"))
                    changed = bool(entry.get("changed"))
                    if ok:
                        msg = (
                            f"LX 音源「{entry['name']}」已更新到版本 {entry['version']}"
                            if changed else f"LX 音源「{entry['name']}」已是最新版本（{entry['version']}）"
                        )
                    else:
                        msg = f"更新后校验失败：{entry.get('last_error') or '未知错误'}"
                    self.writer.send(
                        "lxSourceResult", request_id=req_id, action="update",
                        ok=ok, message=msg, entry=entry, sources=self._lx.list_sources(),
                    )
                except Exception as exc:
                    self.writer.send(
                        "lxSourceResult", request_id=req_id, action="update",
                        ok=False, message=f"在线更新失败：{exc}", sources=self._lx.list_sources(),
                    )
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "lxSetEnabled":
            source_id = str(cmd.get("sourceId", "")).strip()
            enabled = bool(cmd.get("enabled", True))
            sources = self._lx.set_enabled(source_id, enabled)
            self.writer.send("lxSources", request_id=req_id, ok=True, sources=sources, nodeAvailable=bool(find_node_executable()))
            return True

        if action == "lxRemoveSource":
            source_id = str(cmd.get("sourceId", "")).strip()
            sources = self._lx.remove_source(source_id)
            self.writer.send("lxSources", request_id=req_id, ok=True, sources=sources, nodeAvailable=bool(find_node_executable()))
            return True

        if action == "lxTestSource":
            source_id = str(cmd.get("sourceId", "")).strip()
            def work():
                res = self._lx.test_source(source_id)
                entry = res.get("entry") or {}
                ok = bool(res.get("ok"))
                msg = (
                    f"音源「{entry.get('name', '')}」校验通过，支持平台：{', '.join((entry.get('sources') or {}).keys()) or '默认'}"
                    if ok else f"音源校验失败：{res.get('error') or '未知错误'}"
                )
                self.writer.send(
                    "lxSourceResult", request_id=req_id, action="test",
                    ok=ok, message=msg, entry=entry, sources=self._lx.list_sources(),
                )
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "playAccompaniment":
            song_id = str(cmd.get("songId", "")).strip()
            title = str(cmd.get("title", "")).strip()
            artist = str(cmd.get("artist", "")).strip()
            album = str(cmd.get("album", "")).strip()
            duration = float(cmd.get("duration") or 0.0)
            audio_url = str(cmd.get("audioUrl", "")).strip()
            source_id = str(cmd.get("sourceId", "")).strip()
            pref_raw = str(cmd.get("preferredPlatform") or "").strip()
            locked_plat = normalize_sources([pref_raw])[0] if pref_raw else ""
            with self._play_acc_lock:
                self._play_acc_gen += 1
                my_gen = self._play_acc_gen
            self._player.stop_silent()
            def _is_stale() -> bool:
                with self._play_acc_lock:
                    return my_gen != self._play_acc_gen
            def work():
                try:
                    if _is_stale():
                        return
                    if audio_url and os.path.isfile(audio_url):
                        self._player.play_file(audio_url, title=title, expected_duration=duration)
                        return
                    if audio_url and audio_url.startswith(("http://", "https://")):
                        self._player.play_url(audio_url, title=title, expected_duration=duration)
                        return

                    candidates_to_try: list[tuple[str, str, str, float, str]] = []
                    if locked_plat:
                        # 用户显式指定了单一平台：严格仅从该平台获取音频，不跨平台串源！
                        if song_id.startswith(f"{locked_plat}:"):
                            candidates_to_try.append((song_id, title, artist, duration, album))
                        else:
                            for bh in fast_bridge_candidates(title, artist, target_duration=duration, platforms=(locked_plat,)):
                                candidates_to_try.append((bh.song_id, bh.title or title, bh.artist or artist, bh.duration or duration, bh.album or album))
                    else:
                        if song_id and not song_id.startswith(("local:", "lrclib:")):
                            candidates_to_try.append((song_id, title, artist, duration, album))
                        else:
                            # 本地缓存曲目：毫秒级并行元信息桥接（严格过滤 DJ/试听/时长不匹配）
                            for bh in fast_bridge_candidates(title, artist, target_duration=duration):
                                candidates_to_try.append((bh.song_id, bh.title or title, bh.artist or artist, bh.duration or duration, bh.album or album))

                    bad_source_ids: set[str] = set()

                    def _attempt_play(cand_list: list[tuple[str, str, str, float, str]], idx: int = 0) -> None:
                        if _is_stale():
                            return
                        lx_err = ""
                        for ci in range(idx, len(cand_list)):
                            c_sid, c_title, c_artist, c_dur, c_album = cand_list[ci]
                            if _is_stale():
                                return
                            plat, minfo = build_lx_music_info(c_sid, c_title, c_artist, duration=c_dur, album=c_album)
                            if plat not in ("tx", "wy", "kg", "kw", "mg"):
                                continue
                            lx_res = self._lx.resolve_music_url(
                                plat,
                                minfo,
                                source_id=source_id,
                                verify_playable=True,
                                expected_duration=c_dur,
                                exclude_source_ids=bad_source_ids if bad_source_ids else None,
                            )
                            if lx_res.get("ok") and lx_res.get("url"):
                                play_url = str(lx_res["url"])
                                used_sid = str(lx_res.get("source_id") or "")
                                used_q = str(lx_res.get("quality") or "")

                                def _on_dur_mismatch(actual_d: float, expect_d: float, _plat=plat, _c_sid=c_sid, _used=used_sid, _ci=ci):
                                    if _is_stale():
                                        return
                                    if _used:
                                        bad_source_ids.add(_used)
                                        self._lx.penalize_source(
                                            _used,
                                            delta=-10,
                                            reason=f"时长不匹配（实测 {actual_d:.0f}s vs 预期 {expect_d:.0f}s）",
                                        )
                                    self._lx.invalidate_url_cache(_plat, _c_sid.split(":", 1)[1] if ":" in _c_sid else _c_sid)
                                    # 同一曲目剔除错版源后再试，或切到下一候选项
                                    _attempt_play(cand_list, _ci)

                                self._player.play_url(
                                    play_url,
                                    title=c_title or title,
                                    expected_duration=c_dur,
                                    total_bytes=int(lx_res.get("total_bytes") or 0),
                                    content_type=str(lx_res.get("content_type") or ""),
                                    cache_key=f"{c_sid}:{used_q}:{used_sid}",
                                    on_mismatch=_on_dur_mismatch,
                                )
                                return
                            lx_err = str(lx_res.get("error") or lx_err)

                        # 未锁定单平台且原始平台全部解析失败时，按防 DJ 桥接自动尝试其余平台一次
                        if not locked_plat and idx == 0 and len(cand_list) == 1 and song_id and not song_id.startswith("local:"):
                            orig_plat = song_id.split(":", 1)[0]
                            others = tuple(p for p in ("qqmusic", "netease", "kuwo", "kugou", "migu") if p != orig_plat)
                            extra = [
                                (bh.song_id, bh.title or title, bh.artist or artist, bh.duration or duration, bh.album or album)
                                for bh in fast_bridge_candidates(title, artist, target_duration=duration, platforms=others)
                            ]
                            if extra and not _is_stale():
                                _attempt_play(cand_list + extra, 1)
                                return

                        # 免登录兜底（若锁定了非网易云平台则不跨平台兜底网易云）
                        if not locked_plat or locked_plat == "netease":
                            for c_sid, c_title, _, c_dur, _ in cand_list:
                                if _is_stale():
                                    return
                                fb_url = resolve_direct_fallback_audio_url(c_sid)
                                if fb_url:
                                    self._player.play_url(fb_url, title=c_title or title, expected_duration=c_dur, cache_key=f"direct:{c_sid}")
                                    return

                        if not _is_stale():
                            hint = lx_err or "未找到完整可播放的音频地址；请检查 LX 音源或更换平台"
                            self.writer.send("accompanimentState", request_id=req_id, status="error", ok=False, message=hint, title=title)

                    _attempt_play(candidates_to_try, 0)
                except Exception as exc:
                    if not _is_stale():
                        self.writer.send("accompanimentState", request_id=req_id, status="error", ok=False, message=f"播放失败：{exc}", title=title)
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "pauseAccompaniment":
            self._player.pause()
            return True

        if action == "resumeAccompaniment":
            self._player.resume()
            return True

        if action == "toggleAccompaniment":
            self._player.toggle_pause()
            return True

        if action == "stopAccompaniment":
            with self._play_acc_lock:
                self._play_acc_gen += 1
            self._player.stop()
            return True

        if action == "seekAccompaniment":
            self._player.seek(float(cmd.get("position") or 0.0))
            return True

        if action == "seekRelativeAccompaniment":
            self._player.seek_relative(float(cmd.get("delta") or 0.0))
            return True

        if action == "setAccompanimentVolume":
            self._player.set_volume(int(cmd.get("volume", 85)))
            return True

        if action == "startMediaSync":
            self._smtc.start()
            return True

        if action == "stopMediaSync":
            self._smtc.stop()
            return True

        if action == "listModels":
            model_dir = str(cmd.get("modelDirectory") or DEFAULT_MODEL_DIR)
            verify = bool(cmd.get("verifyHash", False))
            def work():
                try:
                    models = ModelStore(model_dir).inspect_all(verify_hash=verify)
                    self.writer.send("models", request_id=req_id, models=models)
                except Exception as exc:
                    self.writer.send("error", request_id=req_id, code="models", message=f"模型校验失败：{exc}")
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "downloadModel":
            tier = str(cmd.get("tier", "low"))
            model_dir = str(cmd.get("modelDirectory") or DEFAULT_MODEL_DIR)
            mirror = str(cmd.get("mirror", "cn_direct"))
            self._download_cancel.clear()
            def work():
                try:
                    info = ModelDownloader(self.writer, self._download_cancel).download(tier, model_dir, mirror=mirror, request_id=req_id)
                    self.writer.send("downloadComplete", request_id=req_id, tier=tier, model=info)
                except InterruptedError:
                    self.writer.send("error", request_id=req_id, code="cancelled", message="模型下载已取消")
                except Exception as exc:
                    self.writer.send("error", request_id=req_id, code="download", message=str(exc))
            self._download_thread = threading.Thread(target=work, daemon=True)
            self._download_thread.start()
            return True

        if action == "cancelDownload":
            self._download_cancel.set()
            self._deploy_cancel.set()
            return True

        if action == "importModel":
            tier = str(cmd.get("tier", "low"))
            source_path = str(cmd.get("path", ""))
            model_dir = str(cmd.get("modelDirectory") or DEFAULT_MODEL_DIR)
            self._download_cancel.clear()
            def work():
                try:
                    info = ModelDownloader(self.writer, self._download_cancel).import_offline(tier, source_path, model_dir, request_id=req_id)
                    self.writer.send("importComplete", request_id=req_id, tier=tier, model=info)
                except Exception as exc:
                    self.writer.send("error", request_id=req_id, code="import", message=str(exc))
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "checkRuntime":
            def work():
                try:
                    self.writer.send("runtimeStatus", request_id=req_id, status=runtime_status())
                except Exception as exc:
                    self.writer.send("runtimeError", request_id=req_id, message=str(exc))
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "installRuntime":
            profile = str(cmd.get("profile", "core"))
            mirror = str(cmd.get("mirror", "cn_direct"))
            self._runtime_cancel.clear()
            def work():
                try:
                    status = install_profile(
                        profile,
                        mirror=mirror,
                        on_status=lambda text: self.writer.send("runtimeProgress", request_id=req_id, status=text),
                        cancel_event=self._runtime_cancel,
                    )
                    self.writer.send("runtimeComplete", request_id=req_id, status=status)
                except InterruptedError:
                    self.writer.send("runtimeError", request_id=req_id, message="依赖安装已取消（已下载的分片缓存已保留，下次可继续断点续传）")
                except Exception as exc:
                    self.writer.send("runtimeError", request_id=req_id, message=str(exc))
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "cancelRuntime":
            self._runtime_cancel.set()
            self._deploy_cancel.set()
            return True

        if action == "cancelDeploy":
            self._deploy_cancel.set()
            self._download_cancel.set()
            self._runtime_cancel.set()
            return True

        if action == "smartDeploy":
            tiers = list(cmd.get("tiers") or [])
            model_dir = str(cmd.get("modelDirectory") or DEFAULT_MODEL_DIR)
            mirror = str(cmd.get("mirror", "cn_direct"))
            self._deploy_cancel.clear()
            self._download_cancel.clear()
            self._runtime_cancel.clear()

            def work():
                if not self._deploy_lock.acquire(blocking=False):
                    self.writer.send("deployComplete", request_id=req_id, ok=False, cancelled=False, message="已有部署或下载任务正在进行，请稍候或先取消当前任务")
                    return
                try:
                    rt_st = runtime_status()
                    models_before = ModelStore(model_dir).inspect_all(verify_hash=False)
                    plan = plan_smart_deployment(tiers, rt_st, models_before)
                    self.writer.send("deployProgress", request_id=req_id, stage="plan", message=plan["summary"], plan=plan)
                    if not plan["selectedTiers"]:
                        self.writer.send("deployComplete", request_id=req_id, ok=False, cancelled=False, message=plan["summary"], plan=plan)
                        return
                    if plan["nothingToDo"]:
                        self.writer.send("models", request_id=req_id, models=models_before)
                        self.writer.send("runtimeStatus", request_id=req_id, status=rt_st)
                        self.writer.send("deployComplete", request_id=req_id, ok=True, cancelled=False, skipped=True, plan=plan, runtime=rt_st, models=models_before, message=plan["summary"])
                        return

                    profiles = list(plan.get("runtimeProfiles") or ([plan["runtimeProfile"]] if plan.get("runtimeProfile") else []))
                    prof_names = {
                        "base": "公共音频基础包（numpy/sounddevice/soxr）",
                        "sherpa": "ONNX 引擎（SenseVoice / FireRedASR）",
                        "llama": "Vulkan/CPU 轻量推理引擎（llama.cpp，免 PyTorch）",
                        "qwen": "Qwen3-ASR 完整 CUDA 引擎",
                        "core": "轻量核心依赖",
                        "full": "完整 CUDA 依赖",
                    }
                    for p_idx, prof in enumerate(profiles, 1):
                        if self._deploy_cancel.is_set():
                            raise InterruptedError("智能部署已取消")
                        prof_label = prof_names.get(prof, prof)
                        self.writer.send(
                            "deployProgress", request_id=req_id, stage="runtime", profile=prof,
                            message=f"正在部署运行库（{p_idx}/{len(profiles)}）：{prof_label}…",
                        )
                        rt_st = install_profile(
                            prof,
                            mirror=mirror,
                            on_status=lambda text: self.writer.send("runtimeProgress", request_id=req_id, status=text),
                            cancel_event=self._deploy_cancel,
                        )
                        self.writer.send("runtimeStatus", request_id=req_id, status=rt_st)

                    missing = list(plan["missingModels"])
                    total_models = len(missing)
                    for idx, tier in enumerate(missing, 1):
                        if self._deploy_cancel.is_set():
                            raise InterruptedError("智能部署已取消")
                        self.writer.send("deployProgress", request_id=req_id, stage="model", tier=tier, message=f"正在下载模型（{idx}/{total_models}）：{tier}…")
                        ModelDownloader(self.writer, self._deploy_cancel).download(tier, model_dir, mirror=mirror, request_id=req_id)

                    models_after = ModelStore(model_dir).inspect_all(verify_hash=False)
                    rt_st = runtime_status()
                    self.writer.send("runtimeStatus", request_id=req_id, status=rt_st)
                    self.writer.send("models", request_id=req_id, models=models_after)
                    self.writer.send(
                        "deployComplete",
                        request_id=req_id,
                        ok=True,
                        cancelled=False,
                        skipped=False,
                        plan=plan,
                        runtime=rt_st,
                        models=models_after,
                        message="智能部署全部完成，所选模型与运行环境已就绪！",
                    )
                except InterruptedError:
                    self.writer.send(
                        "deployComplete", request_id=req_id, ok=False, cancelled=True,
                        message="已取消智能部署（已完成的分片缓存已保留，下次将 0 重复流量续传）",
                    )
                except Exception as exc:
                    self.writer.send("deployComplete", request_id=req_id, ok=False, cancelled=False, message=f"智能部署失败：{exc}")
                finally:
                    self._deploy_lock.release()

            threading.Thread(target=work, name="SidecarSmartDeploy", daemon=True).start()
            return True

        if action == "clearCache":
            model_dir = str(cmd.get("modelDirectory") or DEFAULT_MODEL_DIR)
            def work():
                try:
                    w_res = clear_wheel_cache()
                    s_res = ModelStore(model_dir).clear_staging()
                    freed = int(w_res.get("freedBytes", 0)) + int(s_res.get("freedBytes", 0))
                    rt_st = runtime_status()
                    models = ModelStore(model_dir).inspect_all(verify_hash=False)
                    self.writer.send("runtimeStatus", request_id=req_id, status=rt_st)
                    self.writer.send("models", request_id=req_id, models=models)
                    self.writer.send(
                        "spaceCleaned", request_id=req_id, kind="cache",
                        freedBytes=freed, runtime=rt_st, models=models,
                        message=f"已清理安装与临时分片缓存，共释放 {freed / (1024 * 1024):.1f} MB 空间",
                    )
                except Exception as exc:
                    self.writer.send("error", request_id=req_id, code="clearCache", message=f"清理缓存失败：{exc}")
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "deleteModels":
            tiers = [str(t) for t in (cmd.get("tiers") or [])]
            model_dir = str(cmd.get("modelDirectory") or DEFAULT_MODEL_DIR)
            def work():
                try:
                    # 如果正加载着要删除的模型，先释放句柄避免 Windows 文件占用
                    with self._asr_lock:
                        if self._asr is not None and self._asr_key and self._asr_key[0] in tiers:
                            try:
                                self._asr.close()
                            except Exception:
                                pass
                            self._asr = None
                            self._asr_key = None
                    store = ModelStore(model_dir)
                    freed = 0
                    removed_tiers: list[str] = []
                    for t in tiers:
                        res = store.delete_tier(t)
                        if res.get("existed"):
                            removed_tiers.append(t)
                            freed += int(res.get("freedBytes", 0))
                    models = store.inspect_all(verify_hash=False)
                    rt_st = runtime_status()
                    self.writer.send("runtimeStatus", request_id=req_id, status=rt_st)
                    self.writer.send("models", request_id=req_id, models=models)
                    msg = (
                        f"已删除 {len(removed_tiers)} 个模型（{', '.join(removed_tiers)}），共释放 {freed / (1024 * 1024):.1f} MB 空间"
                        if removed_tiers else "所选模型尚未下载，无需删除"
                    )
                    self.writer.send(
                        "spaceCleaned", request_id=req_id, kind="models",
                        tiers=removed_tiers, freedBytes=freed, runtime=rt_st, models=models, message=msg,
                    )
                except Exception as exc:
                    self.writer.send("error", request_id=req_id, code="deleteModels", message=f"删除模型失败：{exc}")
            threading.Thread(target=work, daemon=True).start()
            return True

        if action == "cancelAlign":
            self._align_cancel.set()
            return True

        if action == "alignLyrics":
            audio_path = str(cmd.get("audioPath") or "")
            lyrics_text = str(cmd.get("lyricsText") or "")
            language = str(cmd.get("language") or "zh")
            title = str(cmd.get("title") or "")
            artist = str(cmd.get("artist") or "")
            model_dir = str(cmd.get("modelDirectory") or DEFAULT_MODEL_DIR)
            profiles = cmd.get("languageProfiles") if isinstance(cmd.get("languageProfiles"), dict) else self._language_profiles
            self._align_cancel.clear()

            def release_asr_for_align():
                if self._asr is not None:
                    try:
                        self._asr.close()
                    except Exception:
                        pass
                    self._asr = None
                    self._asr_key = None

            def work():
                if not self._align_lock.acquire(blocking=False):
                    self.writer.send("alignComplete", request_id=req_id, ok=False, cancelled=False, message="已有离线 LRC 打轴任务正在进行，请稍候或先取消当前任务")
                    return
                try:
                    from sidecar.aligner import align_audio_to_lrc
                    store = ModelStore(model_dir)
                    st = store.inspect("aligner", verify_hash=False)
                    if not st.get("valid"):
                        raise RuntimeError(f"离线打轴模型尚未就绪（{st.get('reason') or '未下载'}），请先在“语音识别与模型管理”中勾选并部署“LRC 自动打轴”模型。")
                    if not st.get("runtimeReady"):
                        raise RuntimeError("Qwen 完整运行库尚未安装，请先在“语音识别与模型管理”中部署“LRC 自动打轴”模型。")
                    res = align_audio_to_lrc(
                        audio_path=audio_path,
                        lyrics_text=lyrics_text,
                        model_dir=st["path"],
                        language=language,
                        language_profiles=profiles,
                        title=title,
                        artist=artist,
                        asr_lock=self._asr_lock,
                        release_asr_cb=release_asr_for_align,
                        on_progress=lambda pct, stage, msg: self.writer.send(
                            "alignProgress", request_id=req_id, percent=pct, stage=stage, message=msg,
                        ),
                        cancel_event=self._align_cancel,
                    )
                    self.writer.send(
                        "alignComplete",
                        request_id=req_id,
                        ok=True,
                        cancelled=False,
                        title=title,
                        artist=artist,
                        lrcText=res["lrcText"],
                        enhancedLrcText=res["enhancedLrcText"],
                        srtText=res["srtText"],
                        vttText=res["vttText"],
                        lineCount=res["lineCount"],
                        duration=res["duration"],
                        language=res["language"],
                        device=res["device"],
                        message=f"离线打轴完成（共 {res['lineCount']} 句，时长 {res['duration']:.1f} 秒，可导出增强 LRC / 标准 LRC / SRT / VTT）",
                    )
                except InterruptedError:
                    self.writer.send("alignComplete", request_id=req_id, ok=False, cancelled=True, message="已取消离线 LRC 打轴任务")
                except Exception as exc:
                    self.writer.send("alignComplete", request_id=req_id, ok=False, cancelled=False, message=f"离线打轴失败：{exc}")
                finally:
                    self._align_lock.release()

            threading.Thread(target=work, name="SidecarAlignLyrics", daemon=True).start()
            return True

        return True

    def serve_forever(self) -> None:
        self.writer.send("ready", version="0.1.0")
        raw_stdin = getattr(sys.stdin, "buffer", None)
        if raw_stdin is not None:
            for raw_bytes in iter(raw_stdin.readline, b""):
                line = raw_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    cmd = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(cmd, dict):
                    if not self.handle(cmd):
                        break
        else:
            for raw_line in sys.stdin:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    cmd = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(cmd, dict):
                    if not self.handle(cmd):
                        break


def main() -> int:
    parser = argparse.ArgumentParser(description="Voice Prompter Sidecar")
    parser.add_argument("--mode", default="serve", choices=("serve", "recognize", "runtime-info"))
    args = parser.parse_args()
    if args.mode == "runtime-info":
        print(json.dumps(runtime_status(), ensure_ascii=False))
        return 0
    # 若已安装 numpy / scipy，在主线程启动子线程前先预热，彻底规避 Windows 下后台线程首次加载
    # torch._C -> numpy._core._multiarray_umath 或 sklearn -> scipy.linalg._fblas (OpenBLAS) 引发的 DLL 死锁；
    # 0 依赖裸环境静默跳过，保持 0 依赖可启动。
    try:
        import numpy  # noqa: F401
    except ImportError:
        pass
    try:
        import scipy.linalg.blas  # noqa: F401
    except ImportError:
        pass
    writer = EventWriter(hijack_stdout=True)
    server = SidecarServer(writer)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
