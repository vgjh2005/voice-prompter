"""Voice Prompter 2.0 应用编排控制器。

职责清晰：
- 持有单一真相源 AppStateStore（任何状态变化自动推送给菜单和 UI，永不同步滞后）；
- 编排纯 Python 核心引擎（TimedDocument / HybridMatcher / LookaheadScheduler / LanguageTracker）；
- 管理统一 Sidecar 进程与 64/32 位独立语音宿主（含独立声卡 + 单耳耳返 + 播报耗时自校准）；
- 支持演讲、弹唱/清唱、伴奏同步三种模式与“唱一句自动找歌词 + 本地 LRC 缓存”。
"""
from __future__ import annotations

import os
import subprocess
import time
import webbrowser
from pathlib import Path

import api
import globalVars
import gui
import speech
import wx
from logHandler import log

from .. import settings
from ..config import (
    BACKEND_LABELS,
    CLIPBOARD_POLL_MS,
    EAR_CHANNEL_LABELS,
    HEARTBEAT_TIMEOUT_SECONDS,
    LENGTH_LABELS,
    MAX_RESTARTS,
    MODE_LABELS,
    PROCESS_START_TIMEOUT_SECONDS,
    PROCESS_STOP_TIMEOUT_SECONDS,
    PROMPT_CONFIG,
    TIER_LABELS,
    TIMING_LABELS,
    UI_POLL_MS,
    VALID_MODES,
)
from ..core.document import DocumentError, TimedDocument, extract_remaining_text, load_text_file, normalize_text
from ..core.language import LanguageTracker, parse_voice_command
from ..core.language_packs import get_registry
from ..core.matcher import HybridMatcher
from ..core.phonetics import sync_custom_language_packs
from ..core.rate import SpeakingRateFollower
from ..core.scheduler import LookaheadScheduler, SpeechDurationEstimator, format_prompt_text
from ..core.state import AppStateStore
from ..services.clipboard import ClipboardMonitor
from ..services.lyrics_cache import LocalLyricsLibrary, SongCandidate
from ..services.protocol import SidecarProtocol, make_command
from ..services.runtime_env import (
    DEFAULT_MANAGED_RUNTIME_DIR,
    bootstrap_standalone_python,
    check_wipe_safety,
    clear_local_deploy_cache,
    clear_runtime_cache,
    delete_local_model_tiers,
    resolve_runtime,
    wipe_runtime_directory,
)
from ..services.session import SessionStore
from ..services.voice import VoiceRouter, split_voice
from ..ui.command_layer import CommandLayerController
from ..ui.menu import PrompterMenuView


class PrompterController:
    def __init__(self, plugin):
        settings.initialize()
        self.plugin = plugin
        self.ready = False

        # 核心纯 Python 状态与算法引擎
        self.store = AppStateStore()
        self.language_packs = get_registry()
        self.language_packs.set_directory(settings.get("languagesDirectory"))
        sync_custom_language_packs(self.language_packs.reload())
        self.document: TimedDocument | None = None
        self.matcher = HybridMatcher()
        self.language = LanguageTracker(settings.get("language"), registry=self.language_packs)
        self.rate_follower = SpeakingRateFollower()
        self.duration_estimator = SpeechDurationEstimator()
        self.scheduler = LookaheadScheduler(self.duration_estimator)
        self.lyrics_library = LocalLyricsLibrary(settings.get("lyricsDirectory"))

        # 共享独立语音宿主池（按 driver + output_device 复用单进程，异步预热、近 0ms 发声；支持任意扩展语言独立音色）
        self.voice = VoiceRouter(
            voice_getter=self._resolve_voice_for_lang,
            device_getter=lambda: settings.get("promptOutputDevice") or "default",
            ear_getter=lambda: settings.get("promptEarChannel") or "both",
        )

        # 统一 Sidecar 子进程状态
        self._sidecar: SidecarProtocol | None = None
        self._launch_id = 0
        self._session_id = 0
        self._request_id = 0
        self._last_sequence = 0
        self._sidecar_ready = False
        self._last_heartbeat = 0.0
        self._restarts = 0
        self._awaiting_initial_prompt = False
        self._completed_index = -1

        # 播报保护与耗时跟踪
        self._speech_token = 0
        self._announce_token = 0
        self._prompt_active = False
        self._prompt_started = 0.0
        self._prompt_finished_at = 0.0
        self._prompt_language = "zh"
        self._protected_until = 0.0
        self._prepared_index = -1
        self._prepared_text = ""

        # 句内忘词/卡壳续词提醒状态
        self._last_progress_at = 0.0
        self._last_progress_chars = 0
        self._stall_reminded_count = 0
        self._last_stall_remind_at = 0.0

        # 搜歌候选与听唱搜歌状态
        self.pending_candidates: list[SongCandidate] = []
        self._sing_search_req_id = 0
        self._sing_search_stage = ""
        self._media_duration = 0.0
        self._search_pending_req_id = 0
        self._search_pending_query = ""
        self._search_pending_deadline = 0.0
        self._search_notify_dialog = False
        self._pending_load_mode: str | None = None

        # 对话框弱引用与定时器跟踪
        self._settings_dialog = None
        self._center_dialog = None
        self._song_dialog = None
        self._lang_dialog = None
        self._align_dialog = None
        self._modal_open = False
        self._pending_timers: list = []
        self._bootstrap_cancel = None

        # 会话与剪贴板
        cfg_dir = globalVars.appArgs.configPath or os.path.expanduser("~")
        self.session = SessionStore(os.path.join(str(cfg_dir), "voicePrompterV2-session.json"))
        self._ui_timer = wx.Timer(gui.mainFrame)
        self._clip_timer = wx.Timer(gui.mainFrame)
        gui.mainFrame.Bind(wx.EVT_TIMER, self._on_tick, self._ui_timer)
        gui.mainFrame.Bind(wx.EVT_TIMER, self._on_clipboard_tick, self._clip_timer)
        self.clipboard = ClipboardMonitor(
            self._clip_timer,
            lambda text: self.load_text(text, from_clipboard=True),
            lambda: self.announce("跟随中，已忽略剪贴板新文本"),
            self._on_clipboard_toggle,
        )

        # UI 层：命令层与单一真相源驱动的托盘菜单
        self.command_layer = CommandLayerController(self)
        self.menu_view = PrompterMenuView(self)
        self.menu_view.attach()

        self._sync_store_basics()
        self._ui_timer.Start(UI_POLL_MS)
        self.clipboard.set_enabled(settings.get("clipboardMonitor"), interval_ms=CLIPBOARD_POLL_MS, getter=api.getClipData)
        self.ready = True

        self.call_later(400, self._warm_voices)
        self.call_later(600, self._preprobe_runtime_async)
        self.call_later(1800, self._preload_asr_async)
        if settings.get("restoreSession") and self.session.load():
            wx.CallAfter(self.announce, "有可供恢复的提词会话，可在 NVDA 选项菜单的 Voice Prompter 中恢复")
        log.info("Voice Prompter 0.1.0 已加载")

    def _preprobe_runtime_async(self) -> None:
        import threading
        threading.Thread(target=self.runtime_selection, name="VP2RuntimeProbe", daemon=True).start()

    def _preload_asr_async(self) -> None:
        """空闲时在后台静默启动 Sidecar 并预热当前识别模型，让后续按下空格开始跟随实现近 0 秒冷启动！"""
        if not self.ready or self.store.state.is_active:
            return
        import threading

        def probe_and_dispatch():
            try:
                sel = self.runtime_selection()
                if not sel.ready:
                    return
                models = self._offline_inspect_models(settings.get("modelDirectory"))
                req_tier = str(settings.get("tier") or "auto")
                has_ready = (
                    any(m.get("valid") for t, m in models.items() if t in {"low", "medium_gguf", "high_gguf", "medium", "high", "firered"})
                    if req_tier == "auto"
                    else bool((models.get(req_tier) or {}).get("valid"))
                )
                if not has_ready:
                    return
                wx.CallAfter(self._send_preload_model)
            except Exception:
                pass

        threading.Thread(target=probe_and_dispatch, name="VP2PreloadProbe", daemon=True).start()

    def _send_preload_model(self) -> None:
        if not self.ready or self.store.state.is_active:
            return
        if self._ensure_sidecar(announce_error=False):
            self._sidecar.send(
                make_command(
                    "preloadModel",
                    request_id=self._next_request_id(),
                    config=self._recognition_config(include_context=False),
                )
            )

    @staticmethod
    def _alive(window) -> bool:
        if window is None:
            return False
        try:
            return bool(window) and not getattr(window, "_closed", False)
        except Exception:
            return False

    def call_later(self, ms: int, callback, *args, **kwargs):
        def runner():
            if self.ready:
                callback(*args, **kwargs)
        timer = wx.CallLater(ms, runner)
        self._pending_timers = [t for t in self._pending_timers if getattr(t, "IsRunning", lambda: False)()]
        self._pending_timers.append(timer)
        return timer

    def _reset_stall_state(self) -> None:
        self._last_progress_at = 0.0
        self._last_progress_chars = 0
        self._stall_reminded_count = 0
        self._last_stall_remind_at = 0.0

    def _sync_store_basics(self) -> None:
        doc = self.document
        self.store.update(
            mode=doc.mode if doc else settings.get("mode"),
            language_status=self.language.status(),
            clipboard_monitor=self.clipboard.enabled,
            has_document=doc is not None,
            document_title=doc.display_title if doc else "",
            document_timed=bool(doc and doc.is_timed),
            sentence_index=doc.index if doc else 0,
            sentence_count=len(doc) if doc else 0,
            pending_song_candidates=len(self.pending_candidates),
        )

    def _next_request_id(self) -> int:
        self._request_id += 1
        return self._request_id

    # ---------- 命令层委托 ----------
    @property
    def command_layer_active(self) -> bool:
        return self.command_layer.active

    def activate_command_layer(self) -> None:
        self.command_layer.activate()

    def activate_sentence_jump(self) -> None:
        self.command_layer.activate_jump(from_layer=False)

    def command_layer_script(self, gesture):
        def run(_gesture):
            self.command_layer.execute(_gesture)
        return run

    def quick_sing_or_pick_script(self, gesture):
        """在听唱录音阶段直接响应 F / Escape，在刚搜出候选歌单的 18 秒内直接响应 1~5 / Escape。"""
        keys = set(self.command_layer.gesture_keys(gesture))
        if not keys:
            return None
        # 如果搜歌对话框正打开且焦点在输入框里，绝不拦截打字键！
        if self._alive(self._song_dialog) and self._song_dialog.IsActive():
            try:
                if wx.Window.FindFocus() is self._song_dialog.query_input:
                    return None
            except Exception:
                pass
        if self.store.state.run_state == "song_search":
            if "f" in keys:
                return lambda _g: self.toggle_sing_search()
            if "escape" in keys:
                return lambda _g: self.stop_follow(announce=True)
            return None
        if self.command_layer.candidate_pick_active:
            digit_map = {str(n): n for n in range(1, 6)}
            digit_map.update({f"numpad{n}": n for n in range(1, 6)})
            for k in keys:
                if k in digit_map:
                    num = digit_map[k]
                    if num <= len(self.pending_candidates):
                        return lambda _g, n=num: self.select_song_candidate(n)
            if "escape" in keys:
                return lambda _g: self.cancel_song_candidates()
        return None

    # ---------- 文稿、模式与会话 ----------
    def load_text(
        self,
        text: str,
        source_path: str = "",
        from_clipboard: bool = False,
        title: str = "",
        artist: str = "",
        target_mode: str | None = None,
    ) -> bool:
        if self.store.state.run_state in {"following", "paused"}:
            self.announce("请先停止跟随，再载入新文稿或歌词")
            return False
        mode = target_mode or settings.get("mode")
        try:
            doc = TimedDocument(text, mode=mode, source_path=source_path, from_clipboard=from_clipboard, title=title, artist=artist)
        except DocumentError as exc:
            self.announce(str(exc))
            return False
        # 如果载入了带时间戳的 LRC 歌词且当前处于演讲模式，自动切为伴奏同步模式。
        if doc.is_timed and doc.mode == "speech":
            doc.change_mode("singing_accompaniment")
            settings.update({"mode": "singing_accompaniment"})
        elif target_mode and target_mode in VALID_MODES:
            settings.update({"mode": target_mode})

        self._cancel_prompt()
        self.document = doc
        self.matcher.reset()
        self.rate_follower.reset()
        self.scheduler.reset()
        self._reset_stall_state()
        self._prepared_index = -1
        self._prepared_text = ""
        self._completed_index = -1
        if self.language.mode == "auto":
            self.language.set_auto()
        self._send_language_config()
        self.session.save(doc, force=True)
        self._sync_store_basics()
        kind_note = "LRC 时间轴歌词" if doc.is_timed else ("剪贴板文稿" if from_clipboard else "文稿")
        self.announce(f"已载入{kind_note}《{doc.display_title}》，共 {len(doc)} 句，当前为{MODE_LABELS.get(doc.mode, doc.mode)}模式")
        return True

    def open_document(self) -> None:
        if not self.store.state.can_capture_clipboard:
            self.announce("请先停止跟随，再打开文稿或歌词")
            return
        if self._modal_open:
            return
        self._modal_open = True
        path = ""
        try:
            gui.mainFrame.prePopup()
            try:
                with wx.FileDialog(
                    gui.mainFrame,
                    "打开 TXT 文稿或 LRC 歌词",
                    defaultDir=settings.get("documentDirectory") or settings.get("lyricsDirectory") or "",
                    wildcard="文稿、歌词与字幕 (*.lrc;*.srt;*.vtt;*.txt)|*.lrc;*.srt;*.vtt;*.txt|LRC 歌词 (*.lrc)|*.lrc|SRT / VTT 字幕 (*.srt;*.vtt)|*.srt;*.vtt|TXT 文稿 (*.txt)|*.txt",
                    style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
                ) as dlg:
                    if dlg.ShowModal() == wx.ID_OK:
                        path = dlg.GetPath()
            finally:
                gui.mainFrame.postPopup()
        finally:
            self._modal_open = False
        if not path:
            return
        try:
            text = load_text_file(path)
        except DocumentError as exc:
            self.announce(str(exc))
            return
        if self.load_text(text, source_path=path):
            settings.update({"documentDirectory": str(Path(path).parent)})

    def capture_clipboard(self) -> None:
        if not self.store.state.can_capture_clipboard:
            self.announce("请先停止跟随，再读取剪贴板")
            return
        if not self.clipboard.read_now(api.getClipData):
            self.announce("剪贴板中没有可载入的纯文本")

    def restore_session(self) -> None:
        if not self.store.state.can_restore_session:
            self.announce("请先停止跟随，再恢复上次会话")
            return
        data = self.session.load()
        if not data:
            self.announce("没有可恢复的历史会话")
            return
        try:
            text = load_text_file(data["path"])
            doc = TimedDocument(
                text, mode=data.get("mode", "speech"), source_path=data["path"],
                title=data.get("title", ""), artist=data.get("artist", ""),
            )
        except DocumentError as exc:
            self.announce(f"会话恢复失败：{exc}")
            return
        changed = bool(data.get("textSha256") and data["textSha256"] != doc.content_hash)
        doc.set_position(0 if changed else int(data.get("position", 0)))
        self.document = doc
        self.matcher.reset()
        self.rate_follower.reset()
        self.scheduler.reset()
        self._sync_store_basics()
        if changed:
            self.session.save(doc, force=True)
            self.announce(f"文件内容已变化，已恢复《{doc.display_title}》到第 1 句，共 {len(doc)} 句")
        else:
            self.announce(f"已恢复《{doc.display_title}》到第 {doc.index + 1} 句，共 {len(doc)} 句")

    def cycle_mode(self) -> None:
        cur = self.document.mode if self.document else settings.get("mode")
        idx = VALID_MODES.index(cur) if cur in VALID_MODES else 0
        nxt = VALID_MODES[(idx + 1) % len(VALID_MODES)]
        settings.update({"mode": nxt})
        if self.document:
            self.document.change_mode(nxt)
            self.session.save(self.document, force=True)
        self.matcher.reset()
        self.rate_follower.reset()
        self.scheduler.reset()
        self._sync_media_sync_state()
        self._sync_store_basics()
        self.announce(f"已切换为{MODE_LABELS.get(nxt, nxt)}模式")

    def cycle_ear_channel(self) -> None:
        order = ("both", "left", "right")
        cur = settings.get("promptEarChannel") or "both"
        nxt = order[(order.index(cur) + 1) % len(order)] if cur in order else "both"
        settings.update({"promptEarChannel": nxt})
        self.voice.apply_ear_channel(nxt)
        self.announce(f"提词声道已切换为：{EAR_CHANNEL_LABELS.get(nxt, nxt)}")

    def nudge_timeline_offset(self, delta: float) -> None:
        off = self.scheduler.nudge_offset(delta)
        direction = f"提前 {off:g} 秒" if off > 0 else (f"延后 {abs(off):g} 秒" if off < 0 else "已归零")
        self.announce(f"伴奏提词时间轴偏移：{direction}")

    # ---------- 统一 Sidecar 进程管理 ----------
    def runtime_selection(self):
        return resolve_runtime(
            settings.get("recognizerRuntimeDirectory") or "",
            addon_root=Path(__file__).resolve().parents[2],
            source_root=Path(__file__).resolve().parents[3],
        )

    def _ensure_sidecar(self, announce_error: bool = True) -> bool:
        if self._sidecar and self._sidecar.running:
            return True
        sel = self.runtime_selection()
        if not sel.ready:
            msg = "；".join(sel.problems) or sel.sidecar.error or "识别后台环境不可用"
            self.store.update(recognizer_status="运行环境不可用")
            if announce_error:
                self.announce(f"识别后台不可用：{msg}。手动提词和本地曲库仍可使用")
            return False

        self._launch_id += 1
        lid = self._launch_id
        self._sidecar_ready = False
        cmd_prefix = [sel.python.path, sel.sidecar.path] if sel.mode == "source" else [sel.sidecar.path]

        def _build_sidecar_env_and_cwd():
            env = os.environ.copy()
            env.pop("PYTHONHOME", None)
            env.pop("PYTHONPATH", None)
            env["PYTHONUNBUFFERED"] = "1"
            prepend_dirs: list[str] = []
            if sel.mode == "source" and sel.python.path:
                py_path = Path(sel.python.path).resolve()
                py_dir = py_path.parent
                venv_root = py_dir.parent if py_dir.name.lower() == "scripts" else py_dir
                for cand in (py_dir, venv_root, venv_root / "DLLs", venv_root / "Library" / "bin"):
                    if cand.is_dir():
                        prepend_dirs.append(str(cand))
                pyvenv_cfg = venv_root / "pyvenv.cfg"
                if pyvenv_cfg.is_file():
                    try:
                        for raw_line in pyvenv_cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                            k, sep, v = raw_line.partition("=")
                            if sep and k.strip().lower() == "home":
                                home_dir = Path(v.strip())
                                for cand in (home_dir, home_dir / "Library" / "bin", home_dir / "DLLs"):
                                    if cand.is_dir():
                                        prepend_dirs.append(str(cand))
                                break
                    except OSError:
                        pass
            # 移除 NVDA 自身目录，避免 NVDA 的 libffi-8.dll / libcrypto-3.dll 劫持独立或 Conda/venv Python 的 _ctypes 等扩展！
            nvda_dir = str(getattr(globalVars, "appDir", "") or "").strip()
            nvda_norm = os.path.normcase(os.path.abspath(nvda_dir)) if nvda_dir else ""
            old_parts = [p for p in env.get("PATH", "").split(os.pathsep) if p]
            filtered = [
                p for p in old_parts
                if not nvda_norm or os.path.normcase(os.path.abspath(p)) != nvda_norm
            ]
            seen_dirs: set[str] = set()
            final_path: list[str] = []
            for p in (*prepend_dirs, *filtered):
                norm = os.path.normcase(os.path.abspath(p))
                if norm not in seen_dirs:
                    seen_dirs.add(norm)
                    final_path.append(p)
            env["PATH"] = os.pathsep.join(final_path)
            cwd = str(Path(sel.sidecar.path).resolve().parent.parent)
            if not os.path.isdir(cwd):
                cwd = str(Path(sel.sidecar.path).resolve().parent)
            return env, cwd

        def popen(_exe, args):
            log_dir = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "VoicePrompterV2"
            log_dir.mkdir(parents=True, exist_ok=True)
            err_stream = (log_dir / "sidecar-last.log").open("ab")
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            env, cwd = _build_sidecar_env_and_cwd()
            try:
                return subprocess.Popen(
                    [*cmd_prefix, *args],
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err_stream,
                    bufsize=0, env=env, cwd=cwd, creationflags=creationflags,
                )
            finally:
                err_stream.close()

        self._sidecar = SidecarProtocol(
            popen,
            lambda evt, cur_lid=lid: wx.CallAfter(self._on_sidecar_event, evt, cur_lid),
            lambda code, closing, cur_lid=lid: wx.CallAfter(self._on_sidecar_exit, cur_lid, code, closing),
            log,
        )
        try:
            self._sidecar.start(sel.sidecar.path, ["--mode", "serve"])
            self._last_heartbeat = time.monotonic()
            self.store.update(recognizer_status="正在启动")
            return True
        except OSError as exc:
            self._sidecar = None
            self.store.update(recognizer_status="启动失败")
            if announce_error:
                self.announce(f"识别后台启动失败：{exc}")
            return False

    def _close_sidecar(self) -> None:
        self._launch_id += 1
        self._session_id += 1
        self._sidecar_ready = False
        proto, self._sidecar = self._sidecar, None
        if proto is not None:
            proto.stop(PROCESS_STOP_TIMEOUT_SECONDS)
        self.store.update(recognizer_status="已停止", microphone_status="released", media_synced=False)

    def _build_context_window(self) -> str:
        """构建当前句及前后邻近句的简洁上下文窗口，供 Qwen3-ASR 动态上下文偏置。"""
        if self.document is None or not settings.get("contextBiasing"):
            return ""
        start = max(0, self.document.index - 1)
        stop = min(len(self.document.utterances), self.document.index + 5)
        parts: list[str] = []
        total = 0
        for idx in range(start, stop):
            txt = (self.document.utterances[idx].text or "").strip()
            if not txt:
                continue
            if total + len(txt) > 200 and parts:
                break
            parts.append(txt)
            total += len(txt) + 1
        return " ".join(parts)[:220]

    def _send_context_update(self) -> None:
        if self._sidecar and self._sidecar.running and self.store.state.run_state in {"loading", "following", "paused"}:
            self._sidecar.send(
                make_command("updateContext", session=self._session_id, context=self._build_context_window())
            )

    def _recognition_config(self, *, include_context: bool = True) -> dict:
        backend = settings.get("audioBackend")
        return {
            "tier": settings.get("tier"),
            "computeDevice": settings.get("computeDevice"),
            "language": self.language.mode,
            "languageProfiles": self.language_packs.sidecar_profiles(),
            "audioBackend": backend,
            "wasapiDevice": settings.get("wasapiDevice"),
            "asioDevice": settings.get("asioDevice"),
            "asioChannel": int(settings.get("asioChannel") or 0),
            "vadMode": settings.get("vadMode"),
            "contextBiasing": bool(settings.get("contextBiasing")),
            "filterNonSpeechEvents": bool(settings.get("filterNonSpeechEvents")),
            "context": self._build_context_window() if include_context else "",
            "modelDirectory": settings.get("modelDirectory"),
            "mediaDuration": self._media_duration,
            "acrHost": settings.get("acrHost") or "",
            "acrAccessKey": settings.get("acrAccessKey") or "",
            "acrAccessSecret": settings.get("acrAccessSecret") or "",
        }

    def _start_recognition_session(self) -> bool:
        if not self._ensure_sidecar():
            self.store.update(run_state="stopped", microphone_status="released")
            return False
        self._session_id += 1
        self._last_sequence = 0
        self._last_heartbeat = time.monotonic()
        ok = self._sidecar.send(make_command("start", session=self._session_id, config=self._recognition_config()))
        if not ok:
            self.store.update(run_state="stopped", microphone_status="released")
            return False
        return True

    def _sync_media_sync_state(self) -> None:
        if not self._sidecar or not self._sidecar.running:
            return
        need_smtc = (
            self.store.state.run_state == "following"
            and self.document is not None
            and self.document.mode == "singing_accompaniment"
            and bool(settings.get("syncWithSystemMedia"))
        )
        self._sidecar.send(make_command("startMediaSync" if need_smtc else "stopMediaSync", session=self._session_id))
        if not need_smtc:
            self.store.update(media_synced=False)

    # ---------- 跟随、暂停、唱一句找歌词 ----------
    def toggle_follow(self) -> None:
        run = self.store.state.run_state
        if run == "song_search":
            self.stop_follow()
            return
        if run in {"loading", "following", "paused"} or (run == "waiting" and not self.document):
            self.stop_follow()
            return
        self.start_follow()

    def start_follow(self) -> None:
        run = self.store.state.run_state
        if run in {"loading", "following", "paused"}:
            self.announce("当前已在跟随中，如需结束请选择停止跟随")
            return
        self._restarts = 0
        self.matcher.reset()
        self.rate_follower.reset_sentence()
        self.scheduler.reset()
        self._reset_stall_state()
        self._completed_index = -1
        self._awaiting_initial_prompt = self.document is not None
        self.store.update(run_state="loading", microphone_status="loading")
        if self._start_recognition_session():
            self.voice.prepare_async("zh")
            self.voice.prepare_async("yue")
            if self.document is None:
                self.announce("正在启动识别，就绪后可说出指令或唱一句找歌词")
            else:
                self.announce(f"正在加载模型并准备{MODE_LABELS.get(self.document.mode, '')}跟随")

    def stop_follow(self, announce: bool = True) -> None:
        was_active = self.store.state.is_active
        was_sing = self.store.state.run_state == "song_search"
        self._awaiting_initial_prompt = False
        self._sing_search_stage = ""
        self._cancel_prompt()
        self.scheduler.reset()
        self.rate_follower.reset_sentence()
        if self._sidecar and self._sidecar.running:
            if was_sing:
                self._sidecar.send(make_command("stopSingSearch", request_id=self._sing_search_req_id, submit=False))
            self._sidecar.send(make_command("stopMediaSync", session=self._session_id))
            self._sidecar.send(make_command("stop", session=self._session_id))
        self.store.update(run_state="stopped", microphone_status="released", media_synced=False)
        if self._alive(self._song_dialog):
            self._song_dialog.set_singing_active(False)
        if announce and was_active:
            self.announce("已停止跟随，麦克风已释放")

    def toggle_pause(self) -> None:
        run = self.store.state.run_state
        if run == "following":
            self._set_paused(True)
        elif run == "paused":
            self._set_paused(False)
        else:
            self.announce("当前没有正在进行的跟随，无法暂停或恢复")

    def _set_paused(self, paused: bool) -> None:
        if paused:
            self._cancel_prompt()
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(make_command("pause", session=self._session_id, paused=paused))
        self.matcher.reset()
        self.rate_follower.reset_sentence()
        self.store.update(run_state="paused" if paused else "following")
        self._sync_media_sync_state()
        self.announce("已暂停自动推进，麦克风仍监听语音指令" if paused else "已恢复自动跟随")

    def toggle_sing_search(self) -> None:
        if self.store.state.run_state == "song_search":
            if self._sing_search_stage in {"listening", "hearing"} and self._sidecar and self._sidecar.running:
                # 正在听唱时再次按 F 或点击按钮：立即提交刚才唱的整段录音进行识别与搜歌！
                self._sing_search_stage = "recognizing"
                self._sidecar.send(make_command("stopSingSearch", request_id=self._sing_search_req_id, submit=True))
                if self._alive(self._song_dialog):
                    self._song_dialog.show_status("正在提交并识别刚才唱的歌词…")
                self.announce("已提交录音，正在识别刚才唱的歌词，请稍候")
                return
            self.stop_follow(announce=False)
            if self._alive(self._song_dialog):
                self._song_dialog.show_status("已取消听唱找歌词。")
            self.announce("已取消听唱找歌词")
            return
        if not self.store.state.can_search_song:
            self.announce("请先停止或暂停当前跟随，再使用唱一句找歌词")
            return
        if not self._ensure_sidecar():
            return
        self._cancel_prompt()
        self._awaiting_initial_prompt = False
        self._sing_search_req_id = self._next_request_id()
        self._sing_search_stage = "loading"
        self.store.update(run_state="song_search", microphone_status="loading")
        if self._alive(self._song_dialog):
            self._song_dialog.set_singing_active(True)
            self._song_dialog.show_status("正在准备听唱搜歌，请稍候…")
        self._sidecar.send(
            make_command("startSingSearch", request_id=self._sing_search_req_id, config=self._recognition_config(include_context=False))
        )
        self.announce("正在准备听唱搜歌，请稍候")

    # ---------- 搜歌与本地曲库 ----------
    def search_songs(self, query: str, notify_dialog: bool = False) -> None:
        query = (query or "").strip()
        if not query:
            return
        self._search_notify_dialog = notify_dialog
        local_hits = self.lyrics_library.search(query, limit=5, language=self.language.language)
        if not settings.get("allowOnlineLyrics"):
            self._present_song_candidates(local_hits, query)
            return
        self._local_search_temp = (query, local_hits)
        if self._ensure_sidecar(announce_error=False):
            req_id = self._next_request_id()
            self._search_pending_req_id = req_id
            self._search_pending_query = query
            self._search_pending_deadline = time.monotonic() + 12.0
            if self._alive(self._song_dialog):
                self._song_dialog.show_status(f"正在联网搜索「{query}」，请稍候…")
            self._sidecar.send(
                make_command(
                    "searchLyrics", request_id=req_id, query=query, limit=6,
                    mediaDuration=self._media_duration,
                )
            )
            self.announce(f"正在搜索「{query}」，请稍候")
        else:
            self._present_song_candidates(local_hits, query)

    def _present_song_candidates(self, candidates: list[SongCandidate], query: str) -> None:
        self.pending_candidates = candidates[:5]
        self._sync_store_basics()
        if self._alive(self._song_dialog):
            summary = (
                f"识别到「{query}」，找到 {len(self.pending_candidates)} 个候选（上下键选择，回车载入）。"
                if self.pending_candidates
                else f"识别到「{query}」，但未找到匹配歌曲。"
            )
            self._song_dialog.show_results(self.pending_candidates, summary)
        if not self.pending_candidates:
            self.command_layer.clear_candidate_picker()
            self.announce(f"识别到「{query}」，但没有找到匹配的歌词，请换一句副歌再试")
            return
        # 自动开启 25 秒免前缀数字选歌模式：完整播报全部候选（最多 5 首），直接按 1~5 载入！
        self.command_layer.activate_candidate_picker(timeout=25.0)
        top = self.pending_candidates[:5]
        spoken = "；".join(f"{i}，{c.title}" + (f"，{c.artist}" if c.artist else "") for i, c in enumerate(top, 1))
        self.announce(
            f"识别到「{query}」，找到 {len(self.pending_candidates)} 首歌曲：{spoken}。"
            f"请直接按数字 1 到 {len(self.pending_candidates)} 载入，或按 Escape 取消"
        )

    def select_song_candidate(self, number: int, target_mode: str | None = None) -> None:
        idx = int(number) - 1
        if not (0 <= idx < len(self.pending_candidates)):
            self.announce("候选歌曲编号超出范围")
            return
        chosen = self.pending_candidates[idx]
        self.pending_candidates.clear()
        self.command_layer.clear_candidate_picker()
        self._sync_store_basics()
        self.load_song_candidate(chosen, target_mode=target_mode)

    def cancel_song_candidates(self) -> None:
        self.pending_candidates.clear()
        self.command_layer.clear_candidate_picker()
        self._sync_store_basics()
        self.announce("已取消选歌")

    def load_song_candidate(self, candidate: SongCandidate, target_mode: str | None = None) -> None:
        # 如果正在跟随或听唱搜歌，先安全停掉以便载入新歌词
        if self.store.state.run_state in {"song_search", "following", "paused"}:
            self.stop_follow(announce=False)
        mode = target_mode or (settings.get("mode") if settings.get("mode") != "speech" else "singing_accompaniment")
        if candidate.lyrics_text:
            path = candidate.path
            if candidate.source != "local":
                saved = self.lyrics_library.save_song(candidate.title, candidate.artist, candidate.lyrics_text, candidate.source)
                path = str(saved)
            self.load_text(candidate.lyrics_text, source_path=path, title=candidate.title, artist=candidate.artist, target_mode=mode)
            return
        if not self._ensure_sidecar():
            return
        self._pending_load_mode = mode
        req_id = self._next_request_id()
        self._sidecar.send(
            make_command(
                "fetchLyrics", request_id=req_id,
                songId=candidate.song_id, title=candidate.title, artist=candidate.artist,
                lyricsText=candidate.lyrics_text,
            )
        )
        self.announce(f"正在下载《{candidate.title}》的 LRC 歌词并缓存到本地…")

    # ---------- Sidecar 事件处理 ----------
    def _on_sidecar_exit(self, launch_id: int, code: int, closing: bool) -> None:
        if launch_id != self._launch_id or closing:
            return
        self._sidecar = None
        self._sidecar_ready = False
        self.store.update(recognizer_status=f"已退出({code})", microphone_status="released", media_synced=False)
        if self.store.state.run_state not in {"loading", "waiting", "following", "paused"}:
            return
        if self._restarts < MAX_RESTARTS:
            self._restarts += 1
            self.announce("识别后台意外断开，正在自动重启一次")
            self._start_recognition_session()
        else:
            self.store.update(run_state="stopped", microphone_status="released")
            self._cancel_prompt()
            self.announce("识别后台再次断开，已停止跟随")

    def _on_sidecar_event(self, event: dict, launch_id: int) -> None:
        if launch_id != self._launch_id:
            return
        kind = event.get("type")

        if kind == "ready":
            self._sidecar_ready = True
            self._last_heartbeat = time.monotonic()
            self.store.update(recognizer_status="就绪")
            return

        if kind == "heartbeat":
            self._sidecar_ready = True
            self._last_heartbeat = time.monotonic()
            mic = str(event.get("microphone") or self.store.state.microphone_status)
            self.store.update(microphone_status=mic, actual_tier=str(event.get("tier") or self.store.state.actual_tier))
            return

        if kind == "state":
            mic = str(event.get("microphone") or self.store.state.microphone_status)
            following = bool(event.get("following"))
            paused = bool(event.get("paused"))
            tier = str(event.get("tier") or self.store.state.actual_tier)
            cur_run = self.store.state.run_state
            new_run = cur_run
            if cur_run == "song_search":
                if following and mic == "capturing":
                    self._sing_search_deadline = time.monotonic() + 18.0
                    self._sing_search_last_speech = 0.0
                    if self._alive(self._song_dialog):
                        self._song_dialog.show_status("正在听唱：请完整唱 1～2 句后停顿 2.5 秒自动搜索，或点击“唱完了，立即搜歌”。")
                    self.announce("请唱 1 到 2 句歌词，唱完停顿两秒自动搜歌，或再按一次 F 立即搜索")
            elif following:
                if mic == "loading":
                    new_run = "loading"
                elif paused:
                    new_run = "paused"
                else:
                    new_run = "following" if self.document else "waiting"
            else:
                new_run = "stopped"
            self.store.update(
                run_state=new_run,
                microphone_status=mic,
                recognizer_status="运行中" if following else "待命",
                actual_tier=tier,
            )
            self._sync_media_sync_state()
            if new_run == "following" and self.document is not None and self._awaiting_initial_prompt:
                self._awaiting_initial_prompt = False
                # 伴奏模式有前奏时先静候时间轴提前提词；演讲/弹唱模式直接先念当前句！
                if not (self.document.mode == "singing_accompaniment" and self.document.is_timed and (self.document.current.start_time or 0) >= 3.0):
                    self._speak_prompt(self.document.index)
                else:
                    self.announce(f"伴奏同步已就绪，《{self.document.display_title}》会在开唱前自动提前报词")
            return

        if kind == "mediaTimeline":
            active = bool(event.get("active"))
            playing = bool(event.get("playing"))
            pos = float(event.get("position") or 0.0)
            dur = float(event.get("duration") or 0.0)
            title = str(event.get("title") or "")
            if dur > 0:
                self._media_duration = dur
            if active:
                self.scheduler.sync_media_timeline(pos, playing, time.monotonic())
            self.store.update(media_synced=bool(active and playing), media_title=title, media_position=pos)
            return

        if kind == "modelPreloaded":
            if event.get("ok"):
                tier = str(event.get("tier") or self.store.state.actual_tier)
                self.store.update(actual_tier=tier, recognizer_status="已预热就绪")
                log.info("Voice Prompter 2 后台模型预热完成（tier=%s，耗时 %.2fs）", tier, float(event.get("seconds") or 0.0))
            return

        if kind == "devices":
            if self._alive(self._settings_dialog):
                self._settings_dialog.handle_devices(event)
            return

        if kind == "audioControlPanel":
            self.announce(str(event.get("message") or "ASIO 控制面板操作完成"))
            return

        if kind == "inputTestStage":
            if self._alive(self._center_dialog):
                self._center_dialog.show_test_stage(str(event.get("stage", "")), str(event.get("message", "")))
            if event.get("stage") == "streaming":
                self.announce("模型已就绪，请对着话筒说话或轻唱几句")
            return

        if kind == "inputLevel":
            if self._alive(self._center_dialog):
                self._center_dialog.show_level(float(event.get("rms", 0.0)), float(event.get("peak", 0.0)))
            return

        if kind == "inputTestResult":
            if self._alive(self._center_dialog):
                self._center_dialog.show_test_result(event)
            self.announce(str(event.get("message") or "话筒预检完成"))
            return

        if kind == "models":
            if self._alive(self._center_dialog):
                self._center_dialog.show_models(event.get("models") or {})
            return

        if kind == "downloadProgress":
            if self._alive(self._center_dialog):
                self._center_dialog.show_download_progress(event)
            return

        if kind == "importProgress":
            if self._alive(self._center_dialog):
                self._center_dialog.show_import_progress(event)
            return

        if kind in {"downloadComplete", "importComplete"}:
            if self._alive(self._center_dialog):
                self._center_dialog.show_task_finished(
                    "模型下载并校验完成" if kind == "downloadComplete" else "离线模型导入完成",
                )
            self.refresh_models(verify_hash=False)
            self.announce("模型下载并校验完成" if kind == "downloadComplete" else "离线模型导入完成")
            return

        if kind == "runtimeStatus":
            if self._alive(self._center_dialog):
                self._center_dialog.show_runtime_status(event.get("status") or {})
            return

        if kind == "runtimeProgress":
            status_text = str(event.get("status") or "")
            if self._alive(self._center_dialog):
                self._center_dialog.show_runtime_progress(status_text)
            return

        if kind == "runtimeComplete":
            if self._alive(self._center_dialog):
                self._center_dialog.show_runtime_status(event.get("status") or {})
            self.refresh_models(verify_hash=False)
            self.announce("运行环境依赖安装完成")
            return

        if kind == "runtimeError":
            if self._alive(self._center_dialog):
                self._center_dialog.show_deploy_error(str(event.get("message") or ""))
            self.announce(f"运行环境任务失败：{event.get('message', '')}")
            return

        if kind == "deployProgress":
            if self._alive(self._center_dialog):
                self._center_dialog.show_deploy_progress(event)
            return

        if kind == "deployComplete":
            if self._alive(self._center_dialog):
                self._center_dialog.show_deploy_complete(event)
            if not event.get("models") and event.get("ok"):
                self.refresh_models(verify_hash=False)
            msg = str(event.get("message") or ("智能部署完成" if event.get("ok") else "智能部署未完成"))
            self.announce(msg)
            return

        if kind == "spaceCleaned":
            if self._alive(self._center_dialog):
                self._center_dialog.show_space_cleaned(event)
            self.announce(str(event.get("message") or "空间清理完成"))
            return

        if kind == "singSearchStage":
            if int(event.get("requestId") or 0) != self._sing_search_req_id:
                return
            stage = str(event.get("stage") or "")
            msg = str(event.get("message") or "")
            self._sing_search_stage = stage
            if stage == "loading":
                if self._alive(self._song_dialog):
                    self._song_dialog.show_status(msg)
                if event.get("slow"):
                    self.announce(msg)
            elif stage == "listening":
                self.store.update(run_state="song_search", microphone_status="capturing")
                if self._alive(self._song_dialog):
                    self._song_dialog.show_status(msg)
                self.announce("麦克风已就绪，请唱 1 到 2 句歌词；唱完停顿两秒自动提交，或再按一次 F 立即搜歌")
            elif stage == "hearing":
                # 正在唱时只静默更新界面文字，绝不插话打断用户演唱！
                if self._alive(self._song_dialog):
                    self._song_dialog.show_status(msg)
            elif stage == "recognizing":
                self.store.update(microphone_status="released")
                if self._alive(self._song_dialog):
                    self._song_dialog.show_status(msg)
                self.announce("听唱结束，正在识别歌词，请稍候")
            elif stage == "searching":
                text = str(event.get("text") or "")
                if self._alive(self._song_dialog):
                    self._song_dialog.show_status(msg)
                    if text:
                        self._song_dialog.query_input.SetValue(text)
                self.announce(f"识别到「{text}」，正在搜索并校对歌词")
            return

        if kind == "singSearchResult":
            if int(event.get("requestId") or 0) != self._sing_search_req_id:
                return
            self._sing_search_stage = ""
            self.store.update(run_state="stopped", microphone_status="released")
            if self._alive(self._song_dialog):
                self._song_dialog.set_singing_active(False)
            if not event.get("ok"):
                err_msg = str(event.get("message") or "听唱搜歌失败")
                if self._alive(self._song_dialog):
                    self._song_dialog.show_status(err_msg)
                self.announce(err_msg)
                return
            query = str(event.get("text") or "").strip()
            local_hits = self.lyrics_library.search(query, limit=5, language=self.language.language)
            online_hits = []
            if settings.get("allowOnlineLyrics"):
                for it in (event.get("items") or []):
                    online_hits.append(
                        SongCandidate(
                            song_id=str(it.get("song_id", "")),
                            title=str(it.get("title", "")),
                            artist=str(it.get("artist", "")),
                            source=str(it.get("source", "online")),
                            has_lrc=bool(it.get("has_lrc")),
                            score=float(it.get("score", 0.8)),
                            preview=str(it.get("preview", "")),
                            lyrics_text=str(it.get("lyrics_text", "")),
                        )
                    )
            merged = list(local_hits)
            seen = {(c.title.lower(), c.artist.lower()) for c in merged}
            for item in online_hits:
                key = (item.title.lower(), item.artist.lower())
                if key not in seen:
                    seen.add(key)
                    merged.append(item)
            self._present_song_candidates(merged, query)
            return

        if kind == "lyricsSearchResult":
            if event.get("requestId") == self._search_pending_req_id:
                self._search_pending_req_id = 0
                self._search_pending_deadline = 0.0
            query = str(event.get("query") or self._search_pending_query or "")
            err_msg = str(event.get("error") or "")
            online_raw = event.get("items") or []
            online_hits = [
                SongCandidate(
                    song_id=str(it.get("song_id", "")),
                    title=str(it.get("title", "")),
                    artist=str(it.get("artist", "")),
                    source=str(it.get("source", "online")),
                    has_lrc=bool(it.get("has_lrc")),
                    score=float(it.get("score", 0.8)),
                    preview=str(it.get("preview", "")),
                    lyrics_text=str(it.get("lyrics_text", "")),
                )
                for it in online_raw
            ]
            local_hits = []
            temp = getattr(self, "_local_search_temp", None)
            if temp and temp[0] == query:
                local_hits = list(temp[1])
            merged = list(local_hits)
            seen = {(c.title.lower(), c.artist.lower()) for c in merged}
            for item in online_hits:
                key = (item.title.lower(), item.artist.lower())
                if key not in seen:
                    seen.add(key)
                    merged.append(item)
            if err_msg and not merged:
                log.warning(f"Voice Prompter 2 联网搜歌词错误：{err_msg}")
            self._present_song_candidates(merged, query)
            return

        if kind == "lyricsFetched":
            if not event.get("ok") or not event.get("lyricsText"):
                self.announce(f"拉取歌词失败：{event.get('error') or '暂无可用歌词'}")
                return
            title = str(event.get("title") or "")
            artist = str(event.get("artist") or "")
            lrc = str(event.get("lyricsText"))
            saved = self.lyrics_library.save_song(title, artist, lrc, source="online")
            mode = self._pending_load_mode or "singing_accompaniment"
            self._pending_load_mode = None
            self.load_text(lrc, source_path=str(saved), title=title, artist=artist, target_mode=mode)
            return

        if kind == "alignProgress":
            if self._alive(self._align_dialog):
                self._align_dialog.show_progress(event)
            return

        if kind == "alignComplete":
            saved_path = ""
            lrc_to_save = str(event.get("enhancedLrcText") or event.get("lrcText") or "")
            if event.get("ok") and lrc_to_save:
                try:
                    saved = self.lyrics_library.save_song(
                        str(event.get("title") or "未命名歌曲"),
                        str(event.get("artist") or ""),
                        lrc_to_save,
                        source="aligner",
                    )
                    saved_path = str(saved)
                except Exception as exc:
                    log.warning(f"Voice Prompter 2 保存自动打轴 LRC 失败：{exc}")
            if self._alive(self._align_dialog):
                self._align_dialog.show_complete(event, saved_path=saved_path)
            self.announce(str(event.get("message") or "离线打轴已结束"))
            return

        if kind == "error":
            msg = str(event.get("message") or "后台识别错误")
            log.warning(f"Voice Prompter 2 后台错误（code={event.get('code', '')}, fatal={event.get('fatal', False)}）：{msg}")
            if self._alive(self._song_dialog) and self.store.state.run_state == "song_search":
                self._song_dialog.show_status(f"听唱搜歌失败：{msg}")
            if event.get("fatal"):
                self.stop_follow(announce=False)
                self.announce(msg + "，已停止跟随")
                if event.get("code") == "noModel":
                    wx.CallAfter(self.open_recognition_center, "models")
            else:
                self.announce(msg)
            return

        if kind in {"partial", "final"}:
            self._handle_recognition_text(event, is_final=(kind == "final"))

    def _handle_recognition_text(self, event: dict, is_final: bool) -> None:
        if event.get("session") != self._session_id:
            return
        seq = int(event.get("sequence", -1))
        if seq <= self._last_sequence:
            return
        self._last_sequence = seq
        text = str(event.get("text") or "").strip()
        if not text:
            return

        run = self.store.state.run_state
        if run == "song_search":
            return

        # 2. 自定义免手语音命令（支持直播防误触前缀、上一句/下一句/再读一遍/从头开始/搜歌/哼唱识别/切换语种等）
        if is_final:
            cmd = parse_voice_command(
                text,
                following=(run == "following"),
                has_candidates=bool(self.pending_candidates),
                registry=self.language_packs,
                commands=settings.get_effective_voice_commands(self.language_packs.custom_packs()),
                prefix=str(settings.get("voiceCommandPrefix") or ""),
                enabled=bool(settings.get("voiceCommandsEnabled")),
                allow_while_following=bool(settings.get("voiceCommandsAllowWhileFollowing")),
            )
            if cmd is not None:
                self._execute_voice_command(*cmd)
                return

        now = time.monotonic()
        protected = (run == "paused") or (now < self._protected_until)
        if run != "following" or self.document is None:
            self.rate_follower.note_timing(now, run == "paused", protected)
            return

        if protected:
            self.rate_follower.note_timing(now, False, True)
            return

        # 3. 字面 + 音素混合匹配
        timing = settings.get("promptTiming")
        if self.document.mode == "singing_live" and timing == "standard":
            # 弹唱模式下若用户未改过时机，自动更积极一些（early），让下句提词更早落入耳中。
            timing = "early"
        decision = self.matcher.process(
            self.document,
            text,
            language=self.language.language,
            final=is_final,
            timing=timing,
            preset=settings.get("matchPreset"),
            phonetic=bool(settings.get("phoneticMatching")),
        )
        ev = decision.evidence
        if ev is not None and ev.index == self.document.index:
            if ev.matched_end > self._last_progress_chars:
                self._last_progress_chars = ev.matched_end
                self._last_progress_at = now
                self._stall_reminded_count = 0
            self.rate_follower.note(
                self.document.index, len(self.document.current.normalized), ev.position, now, False, False,
            )
            # 弹唱或无 SMTC 时用人声校准虚拟时钟；伴奏同步且 SMTC/MPC-HC 活跃时用首句人声自动锁前奏偏移！
            if self.document.is_timed:
                if self.store.state.media_synced:
                    if is_final and ev.similarity >= 0.72 and ev.coverage >= 0.45 and not self.scheduler._offset_locked:
                        locked = self.scheduler.lock_offset_from_asr(self.document, ev.index, self.store.state.media_position)
                        if locked is not None:
                            log.info("Voice Prompter 2 已根据人声自动锁定伴奏偏移：%.2f 秒", locked)
                else:
                    self.scheduler.calibrate_from_asr(self.document, ev.index, now)

        if decision.lost:
            if bool(settings.get("stallReminderEnabled")) and self.document.mode != "singing_accompaniment":
                rescue = (
                    extract_remaining_text(self.document.current.text, self._last_progress_chars, overlap_chars=2)
                    if self._last_progress_chars > 0
                    else self.document.current.text
                )
                self._last_stall_remind_at = now
                self._speak_prompt_text(rescue or self.document.current.text)
            else:
                self.announce("暂时失去位置，请重唱当前句或手动跳句")
        if decision.prepare and self.document.next is not None:
            self._prepared_index = self.document.index + 1
            self._prepared_text = self._build_prompt_text(self._prepared_index)

        if decision.advance_to is not None:
            self._advance_auto(decision.advance_to, decision.recovered)
        elif decision.completed and self._completed_index != self.document.index:
            self._completed_index = self.document.index
            self.announce("全文已演唱完毕。")

    def _finish_sing_search(self, query: str) -> None:
        self._sing_search_buffer.clear()
        self._sing_search_deadline = 0.0
        self.stop_follow(announce=False)
        self.announce(f"已识别歌词“{query}”，正在查找歌曲")
        self.search_songs(query, notify_dialog=self._alive(self._song_dialog))

    def _execute_voice_command(self, category: str, value: str) -> None:
        if category == "language":
            self.set_language(value)
        elif category == "pick_candidate":
            if value == "cancel":
                self.cancel_song_candidates()
            else:
                self.select_song_candidate(int(value))
        elif category == "search_query":
            self.search_songs(value, notify_dialog=self._alive(self._song_dialog))
        elif category == "control":
            if value == "pause" and self.store.state.run_state == "following":
                self._set_paused(True)
            elif value == "resume" and self.store.state.run_state == "paused":
                self._set_paused(False)
            elif value == "stop":
                self.stop_follow()
            elif value in {"search_sing", "sing_search"}:
                if self.store.state.run_state == "following":
                    self.stop_follow(announce=False)
                self.toggle_sing_search()
            elif value == "repeat_current":
                self.repeat_current()
            elif value == "repeat_next":
                self.repeat_next()
            elif value == "next_sentence":
                self.next_sentence()
            elif value == "prev_sentence":
                self.previous_sentence()
            elif value == "restart_document":
                self.restart_document()
            elif value == "cycle_mode":
                self.cycle_mode()

    # ---------- 推进、手动翻句与时间轴提前报词 ----------
    def _build_prompt_text(self, index: int) -> str:
        assert self.document is not None
        utt = self.document.utterances[index]
        lang = self._voice_language()
        pros = self._prosody(lang)
        voice_id = self.voice.describe(lang)
        est = self.duration_estimator.estimate_seconds(utt.text, voice_id, pros["rate"])
        gap = self.document.gap_before(index) if index > 0 else None
        text, _short = format_prompt_text(
            utt,
            length_mode=settings.get("promptLength"),
            available_seconds=gap,
            estimated_full_seconds=est,
        )
        return text

    def _advance_auto(self, index: int, recovered: bool) -> None:
        if self.document is None:
            return
        self.document.set_position(index)
        self._completed_index = -1
        self.matcher.reset()
        self.rate_follower.reset_sentence()
        self._reset_stall_state()
        self.scheduler.mark_cued(index)
        self.session.save(self.document)
        self._sync_store_basics()
        self._send_context_update()
        text = self._prepared_text if (self._prepared_index == index and self._prepared_text) else self._build_prompt_text(index)
        self._prepared_index = -1
        self._prepared_text = ""
        if recovered:
            text = f"已恢复位置。{text}"
        self._speak_prompt_text(text)

    def _on_tick(self, _event) -> None:
        now = time.monotonic()
        if self.command_layer.check_timeout(now):
            self.announce("提词命令层已超时退出")

        # 联网搜歌词超时兜底：防止网络卡住导致用户不知道有没有搜到
        if self._search_pending_req_id and self._search_pending_deadline and now >= self._search_pending_deadline:
            q = self._search_pending_query
            self._search_pending_req_id = 0
            self._search_pending_deadline = 0.0
            local_hits = []
            temp = getattr(self, "_local_search_temp", None)
            if temp and temp[0] == q:
                local_hits = list(temp[1])
            if local_hits:
                self._present_song_candidates(local_hits, q)
            else:
                if self._alive(self._song_dialog):
                    self._song_dialog.show_status(f"搜索“{q}”超时，请检查网络或重试。")
                self.announce(f"搜索“{q}”超时，没有获取到结果，请重试")

        # 伴奏同步 / 弹唱长间奏的 LRC 提前量调度！
        if self.store.state.run_state == "following" and self.document is not None and self.document.is_timed:
            lang = self._voice_language()
            pros = self._prosody(lang)
            actions = self.scheduler.poll(
                self.document,
                now,
                voice_id=self.voice.describe(lang),
                rate=pros["rate"],
                length_mode=settings.get("promptLength"),
                margin_seconds=float(settings.get("lookaheadMarginSeconds")),
                min_lookahead=float(settings.get("minLookaheadSeconds")),
                max_lookahead=float(settings.get("maxLookaheadSeconds")),
                interlude_beep=bool(settings.get("interludeCueBeep")),
                interlude_threshold=float(settings.get("interludeThresholdSeconds")),
            )
            for act in actions:
                if act.kind == "sync_index":
                    self.document.set_position(act.sentence_index)
                    self._sync_store_basics()
                elif act.kind == "prompt":
                    self._speak_prompt_text(act.text)
                elif act.kind == "beep":
                    self.voice.beep(lang)

        # 句内忘词/卡壳自动提醒：演讲与弹唱清唱模式下，若当前句读到一半停住或刚听完没接上，及时续报未读完部分！
        if (
            self.store.state.run_state == "following"
            and self.document is not None
            and self.document.mode != "singing_accompaniment"
            and bool(settings.get("stallReminderEnabled"))
            and not self._prompt_active
            and now >= self._protected_until
            and self._stall_reminded_count < 2
            and self._completed_index != self.document.index
        ):
            idle_since = max(self._prompt_finished_at, self._last_progress_at, self._last_stall_remind_at)
            if idle_since > 0.0:
                base_wait = max(0.8, float(settings.get("stallReminderSeconds") or 2.0))
                sing_extra = 0.6 if self.document.mode == "singing_live" else 0.0
                if self._last_progress_chars > 0:
                    # 已经读了一半但卡住：只精准续报未读完的后半句（带 2 字重叠方便顺畅接词）
                    wait_sec = (base_wait + sing_extra) * (1.0 if self._stall_reminded_count == 0 else 1.5)
                    if now - idle_since >= wait_sec:
                        remainder = extract_remaining_text(
                            self.document.current.text, self._last_progress_chars, overlap_chars=2,
                        )
                        if len(normalize_text(remainder)) >= 2:
                            self._stall_reminded_count += 1
                            self._last_stall_remind_at = now
                            self._speak_prompt_text(remainder)
                else:
                    # 语音库刚念完整句，但用户愣住一直没开口：稍等后重报当前句（演讲模式更快，清唱稍宽）
                    start_extra = 1.5 if self.document.mode == "speech" else 2.6
                    wait_sec = (base_wait + start_extra) * (1.0 if self._stall_reminded_count == 0 else 1.6)
                    if now - idle_since >= wait_sec:
                        self._stall_reminded_count += 1
                        self._last_stall_remind_at = now
                        self._speak_prompt_text(self.document.current.text)

        # 心跳超时自愈
        limit = HEARTBEAT_TIMEOUT_SECONDS if self._sidecar_ready else PROCESS_START_TIMEOUT_SECONDS
        if self._sidecar and self._sidecar.running and now - self._last_heartbeat > limit:
            self._close_sidecar()
            if self.store.state.is_active:
                self.store.update(run_state="stopped", microphone_status="released")
                self.announce("识别后台无响应，已自动停止跟随")

        # 播报超时解保护
        if self._prompt_active and now - self._prompt_started > 10.0:
            self._prompt_active = False
            self._protected_until = 0.0

    def _on_clipboard_tick(self, _event) -> None:
        busy = self.store.state.run_state in {"loading", "following", "paused", "song_search"}
        self.clipboard.poll(api.getClipData, busy=busy)

    def _on_clipboard_toggle(self, enabled: bool) -> None:
        self._sync_store_basics()
        if self.ready:
            self.announce(f"剪贴板监视已{'开启' if enabled else '关闭'}")

    def toggle_clipboard(self) -> None:
        nxt = not settings.get("clipboardMonitor")
        settings.update({"clipboardMonitor": nxt})
        self.clipboard.set_enabled(nxt, interval_ms=CLIPBOARD_POLL_MS, getter=api.getClipData)

    def next_sentence(self) -> None:
        if not self.document:
            self.announce("尚未载入文稿")
            return
        if not self.document.advance():
            self.announce("当前已是最后一句")
            return
        self.matcher.reset()
        self.rate_follower.reset_sentence()
        self._reset_stall_state()
        self.session.save(self.document)
        self._sync_store_basics()
        self._send_context_update()
        self._speak_prompt(self.document.index)

    def previous_sentence(self) -> None:
        if not self.document:
            self.announce("尚未载入文稿")
            return
        if not self.document.previous():
            self.announce("当前已是第一句")
            return
        self.matcher.reset()
        self.rate_follower.reset_sentence()
        self._reset_stall_state()
        self.session.save(self.document)
        self._sync_store_basics()
        self._send_context_update()
        self._speak_prompt(self.document.index)

    def restart_document(self) -> None:
        if not self.document:
            self.announce("尚未载入文稿")
            return
        self.document.set_position(0)
        self._completed_index = -1
        self.matcher.reset()
        self.rate_follower.reset_sentence()
        self.scheduler.reset()
        self._reset_stall_state()
        self.session.save(self.document, force=True)
        self._sync_store_basics()
        self._send_context_update()
        self._speak_prompt_text(f"从头开始。{self.document.current.text}")

    def repeat_current(self) -> None:
        if not self.document:
            self.announce("尚未载入文稿")
            return
        self._speak_prompt_text(self.document.current.text)

    def repeat_next(self) -> None:
        if not self.document:
            self.announce("尚未载入文稿")
            return
        if not self.document.next:
            self.announce("当前已是最后一句")
            return
        self._speak_prompt_text(self.document.next.text)

    def report_sentence_number(self) -> None:
        if not self.document:
            self.announce("尚未载入文稿")
            return
        self.announce(f"当前第 {self.document.index + 1} 句，共 {len(self.document)} 句")

    def jump_to_sentence(self, number: int) -> None:
        if not self.document:
            self.announce("尚未载入文稿")
            return
        if not (1 <= number <= len(self.document)):
            self.announce(f"编号超出范围，请输入 1 到 {len(self.document)}")
            return
        self.document.set_position(number - 1)
        self.matcher.reset()
        self.rate_follower.reset_sentence()
        self._reset_stall_state()
        self.session.save(self.document)
        self._sync_store_basics()
        self._send_context_update()
        self._speak_prompt_text(f"第 {number} 句。{self.document.current.text}")

    # ---------- 语言、扩展语言包与独立播报 ----------
    def _resolve_voice_for_lang(self, lang: str) -> str:
        if lang == "yue":
            return settings.get("promptVoiceYue") or ""
        if lang == "zh":
            return settings.get("promptVoice") or ""
        pack = self.language_packs.get(lang)
        if pack is not None and pack.voice_identifier:
            return pack.voice_identifier
        return settings.get("promptVoice") or ""

    def reload_language_packs(self) -> None:
        sync_custom_language_packs(self.language_packs.reload())
        if self.language.mode != "auto" and self.language_packs.get(self.language.mode) is None:
            self.language.set_auto()
        self._send_language_config()
        self._sync_store_basics()
        for pack in self.language_packs.custom_packs():
            if pack.voice_identifier:
                self.voice.prepare_async(pack.code)

    def open_language_packs(self, parent=None, on_changed=None) -> None:
        if self._alive(self._lang_dialog):
            self._lang_dialog.Raise()
            self._lang_dialog.Show()
            return
        from ..ui.language_packs_dialog import LanguagePacksDialog
        self._lang_dialog = LanguagePacksDialog(parent or gui.mainFrame, self, on_changed=on_changed)
        self._lang_dialog.Show()

    def on_language_packs_closed(self, dialog) -> None:
        if self._lang_dialog is dialog:
            self._lang_dialog = None

    def open_align_dialog(self, parent=None) -> None:
        if self._alive(self._align_dialog):
            self._align_dialog.Raise()
            self._align_dialog.Show()
            return
        from ..ui.align_dialog import AlignLyricsDialog
        self._align_dialog = AlignLyricsDialog(parent or gui.mainFrame, self)
        self._align_dialog.Show()

    def on_align_dialog_closed(self, dialog) -> None:
        if self._align_dialog is dialog:
            self._align_dialog = None

    def start_align_lyrics(self, audio_path: str, lyrics_text: str, *, language: str = "zh", title: str = "", artist: str = "") -> None:
        if self.store.state.is_active:
            self.stop_follow(announce=False)
        if not self._ensure_sidecar():
            if self._alive(self._align_dialog):
                self._align_dialog.show_complete({"ok": False, "message": "识别后台未能启动，请先检查运行环境"})
            return
        self._sidecar.send(
            make_command(
                "alignLyrics",
                request_id=self._next_request_id(),
                audioPath=audio_path,
                lyricsText=lyrics_text,
                language=language,
                title=title,
                artist=artist,
                modelDirectory=settings.get("modelDirectory"),
                languageProfiles=self.language_packs.sidecar_profiles(),
            )
        )

    def cancel_align_lyrics(self) -> None:
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(make_command("cancelAlign", request_id=self._next_request_id()))

    def set_language(self, value: str) -> None:
        if value == "status":
            self.announce(f"当前语言：{self.language.status()}")
            return
        if value == "auto":
            self.language.set_auto()
            self.announce("已恢复自动识别语言")
        else:
            self.language.set_manual(value)
            self.announce(f"已强制设为{self.language_packs.display_name(self.language.language)}")
        self._send_language_config()
        self.rate_follower.reset()
        self._sync_store_basics()

    def _send_language_config(self) -> None:
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(
                make_command(
                    "configure",
                    session=self._session_id,
                    config={
                        "language": self.language.mode,
                        "languageProfiles": self.language_packs.sidecar_profiles(),
                    },
                )
            )

    def _voice_language(self) -> str:
        return self.language.language or "zh"

    def _prosody(self, lang: str) -> dict:
        if lang == "yue":
            return {
                "rate": int(settings.get("promptRateYue")),
                "pitch": int(settings.get("promptPitchYue")),
                "volume": int(settings.get("promptVolumeYue")),
            }
        if lang != "zh":
            pack = self.language_packs.get(lang)
            if pack is not None and pack.voice_identifier:
                return {
                    "rate": int(pack.voice_rate),
                    "pitch": int(pack.voice_pitch),
                    "volume": int(pack.voice_volume),
                }
        return {
            "rate": int(settings.get("promptRate")),
            "pitch": int(settings.get("promptPitch")),
            "volume": int(settings.get("promptVolume")),
        }

    def _warm_voices(self) -> None:
        self.voice.prepare_async("zh")
        self.voice.prepare_async("yue")
        for pack in self.language_packs.custom_packs():
            if pack.voice_identifier:
                self.voice.prepare_async(pack.code)

    def _cancel_prompt(self) -> None:
        self._speech_token += 1
        if self._prompt_active:
            self.voice.cancel(self._prompt_language)
        self._prompt_active = False
        self._protected_until = (
            time.monotonic() + PROMPT_CONFIG["speechProtectionSeconds"]
            if self.store.state.run_state == "following" else 0.0
        )

    def _speak_prompt(self, index: int) -> None:
        if self.document is None:
            return
        self._speak_prompt_text(self._build_prompt_text(index))

    def _speak_prompt_text(self, text: str) -> None:
        if not text:
            return
        self._cancel_prompt()
        lang = self._voice_language()
        pros = self._prosody(lang)
        mode = self.document.mode if self.document else settings.get("mode")
        rate = self.rate_follower.next_rate(pros["rate"], bool(settings.get("followSpeakingRate")), mode)
        self._speech_token += 1
        token = self._speech_token
        self._prompt_language = lang
        self._prompt_active = True
        self._prompt_started = time.monotonic()
        self._protected_until = float("inf") if self.store.state.run_state == "following" else 0.0
        voice_id = self.voice.describe(lang)

        if self.voice.uses_independent_host(lang):
            def on_done(ok: bool, error: str, duration: float):
                if duration > 0.2:
                    self.duration_estimator.observe(text, voice_id, rate, duration)
                wx.CallAfter(self._on_prompt_finished, token, ok, error)

            if self.voice.speak(lang, text, rate=rate, pitch=pros["pitch"], volume=pros["volume"], callback=on_done):
                return

        # 默认语音或独立宿主正在后台热机时：0ms 直接通过 NVDA 立即发声，绝不卡顿按键！
        try:
            speech.cancelSpeech()
        except Exception:
            pass
        speech.speak([text], priority=speech.Spri.NOW)
        self._on_prompt_finished(token, True, "")

    def _on_prompt_finished(self, token: int, ok: bool, error: str) -> None:
        if token != self._speech_token:
            return
        self._prompt_active = False
        now = time.monotonic()
        self._prompt_finished_at = now
        self._protected_until = (
            now + PROMPT_CONFIG["speechProtectionSeconds"]
            if self.store.state.run_state == "following" else 0.0
        )
        if not ok and error:
            log.warning(f"Voice Prompter 2 提词语音播报失败：{error}")

    def announce(self, text: str) -> None:
        """零延迟界面与快捷键播报：先打断旧语音，优先走已热机宿主或 0ms NVDA 直出。"""
        if not self.ready or not text:
            return
        text_str = str(text)
        self._announce_token += 1
        lang = self._voice_language()
        pros = self._prosody(lang)
        if self.voice.uses_independent_host(lang):
            # 若共享宿主已热机，直接 <1ms 写管道发声；未热机绝不阻塞，直接 0ms 走 NVDA！
            if self.voice.speak(
                lang, text_str,
                rate=pros["rate"], pitch=pros["pitch"], volume=pros["volume"],
                ear_override="both",
            ):
                return
        try:
            speech.cancelSpeech()
        except Exception:
            pass
        speech.speak([text_str], priority=speech.Spri.NOW)

    def preview_voice(self, identifier: str, text: str, rate: int, pitch: int, volume: int, output_device: str, ear_channel: str) -> None:
        driver, voice_id = split_voice(identifier)
        if not driver:
            try:
                speech.cancelSpeech()
            except Exception:
                pass
            speech.speak([text], priority=speech.Spri.NOW)
            return
        # 复用共享语音池，已在列表中加载过音色的驱动可 0ms 直接试听，无需重新冷启动进程！
        client = self.voice._get_or_create_client(driver, output_device or "default", ear_channel or "both")
        if client.speak_if_ready(text, voice=voice_id, rate=rate, pitch=pitch, volume=volume, ear_channel=ear_channel):
            return
        import threading
        def start_and_speak():
            try:
                client.start()
                client.speak_if_ready(text, voice=voice_id, rate=rate, pitch=pitch, volume=volume, ear_channel=ear_channel)
            except Exception as exc:
                wx.CallAfter(self.announce, f"试听失败：{exc}")
        threading.Thread(target=start_and_speak, daemon=True).start()

    # ---------- 状态报告与窗口管理 ----------
    def report_status(self) -> None:
        st = self.store.state
        pos = f"《{st.document_title}》第 {st.sentence_index + 1} 句，共 {st.sentence_count} 句" if st.has_document else "未载入文稿"
        msg = (
            f"状态：{st.run_state}；模式：{MODE_LABELS.get(st.mode, st.mode)}；{pos}；"
            f"语言：{st.language_status}；耳返声道：{EAR_CHANNEL_LABELS.get(settings.get('promptEarChannel'), '双耳')}；"
            f"联网搜词：{'开启' if settings.get('allowOnlineLyrics') else '仅离线'}；"
            f"识别程序：{st.recognizer_status}"
        )
        self.announce(msg)

    def open_settings(self) -> None:
        if self._alive(self._settings_dialog):
            self._settings_dialog.Raise()
            self._settings_dialog.Show()
            return
        from ..ui.settings_dialog import SettingsDialog
        self._settings_dialog = SettingsDialog(gui.mainFrame, self)
        self._settings_dialog.Show()

    def on_settings_closed(self, dialog) -> None:
        if self._settings_dialog is dialog:
            self._settings_dialog = None

    def apply_settings(self, new_values: dict) -> None:
        old_voice_keys = ("promptVoice", "promptVoiceYue", "promptOutputDevice")
        voice_restarted = any(k in new_values and settings.get(k) != new_values.get(k) for k in old_voice_keys)
        runtime_changed = (
            "recognizerRuntimeDirectory" in new_values
            and (settings.get("recognizerRuntimeDirectory") or "") != (new_values.get("recognizerRuntimeDirectory") or "")
        )
        model_dir_changed = (
            "modelDirectory" in new_values
            and (settings.get("modelDirectory") or "") != (new_values.get("modelDirectory") or "")
        )
        old_tier = settings.get("tier")
        old_dev = settings.get("computeDevice")
        old_ear = settings.get("promptEarChannel")
        settings.update(new_values)
        if runtime_changed:
            clear_runtime_cache()
            if not self.store.state.is_active:
                import threading
                def restart_sidecar():
                    self._close_sidecar()
                    self.runtime_selection()
                    if self._alive(self._center_dialog):
                        wx.CallAfter(self.refresh_runtime_status)
                        wx.CallAfter(self.refresh_models)
                threading.Thread(target=restart_sidecar, daemon=True).start()
            else:
                self._preprobe_runtime_async()
        elif model_dir_changed and self._alive(self._center_dialog):
            wx.CallAfter(self.refresh_models)

        self.lyrics_library.set_directory(settings.get("lyricsDirectory"))
        self.clipboard.set_enabled(bool(settings.get("clipboardMonitor")), interval_ms=CLIPBOARD_POLL_MS, getter=api.getClipData)
        if settings.get("language") == "auto":
            self.language.set_auto()
        else:
            self.language.set_manual(settings.get("language"))
        self._send_language_config()
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(make_command(
                "configure", session=self._session_id,
                config={
                    "vadMode": settings.get("vadMode"),
                    "contextBiasing": bool(settings.get("contextBiasing")),
                    "filterNonSpeechEvents": bool(settings.get("filterNonSpeechEvents")),
                    "context": self._build_context_window(),
                },
            ))

        if voice_restarted:
            self.voice.close_async()
            self._warm_voices()
        elif old_ear != settings.get("promptEarChannel"):
            self.voice.apply_ear_channel(settings.get("promptEarChannel"))

        if self.document and self.document.mode != settings.get("mode"):
            self.document.change_mode(settings.get("mode"))
        self._sync_media_sync_state()
        self._sync_store_basics()
        if not self.store.state.is_active and (
            ("tier" in new_values and new_values.get("tier") != old_tier)
            or ("computeDevice" in new_values and new_values.get("computeDevice") != old_dev)
            or model_dir_changed
        ):
            self.call_later(400, self._preload_asr_async)
        self.announce("Voice Prompter 设置已保存并应用")

    def open_recognition_center(self, section: str = "overview", parent=None) -> None:
        if not self.store.state.can_open_recognition_center:
            self.announce("请先停止跟随，再打开语音识别与模型管理")
            return
        if self._alive(self._center_dialog):
            self._center_dialog.select_section(section)
            self._center_dialog.Raise()
            self._center_dialog.Show()
            return
        from ..ui.recognition_center import RecognitionCenterDialog
        self._center_dialog = RecognitionCenterDialog(parent or gui.mainFrame, self, initial_section=section)
        self._center_dialog.Show()

    def on_recognition_center_closed(self, dialog) -> None:
        if self._center_dialog is dialog:
            self._center_dialog = None

    def open_song_search(self) -> None:
        if self._alive(self._song_dialog):
            self._song_dialog.Raise()
            self._song_dialog.Show()
            return
        from ..ui.song_search_dialog import SongSearchDialog
        self._song_dialog = SongSearchDialog(gui.mainFrame, self)
        self._song_dialog.Show()

    def on_song_dialog_closed(self, dialog) -> None:
        if self._song_dialog is dialog:
            self._song_dialog = None

    def request_devices(self, backend: str) -> None:
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(make_command("listDevices", request_id=self._next_request_id(), backend=backend))
            return
        import threading
        def start_then_list():
            self.runtime_selection()
            wx.CallAfter(self._request_devices_ready, backend)
        threading.Thread(target=start_then_list, daemon=True).start()

    def _request_devices_ready(self, backend: str) -> None:
        if self.ready and self._ensure_sidecar(announce_error=False):
            self._sidecar.send(make_command("listDevices", request_id=self._next_request_id(), backend=backend))

    def open_asio_control_panel(self, device_id: str) -> None:
        if self._ensure_sidecar():
            self._sidecar.send(make_command("openAsioControlPanel", request_id=self._next_request_id(), device=device_id))

    def start_input_test(self) -> None:
        if self._ensure_sidecar():
            self._sidecar.send(make_command("startInputTest", request_id=self._next_request_id(), config=self._recognition_config()))

    def stop_input_test(self) -> None:
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(make_command("stopInputTest", request_id=self._next_request_id()))

    def _offline_inspect_models(self, model_dir: str) -> dict:
        """当目标运行环境尚未初始化（0 Python）时，直接用纯标准库读取 models.json 检查本地模型文件。"""
        import json
        addon_root = Path(__file__).resolve().parents[2]
        source_root = Path(__file__).resolve().parents[3]
        manifest_path = None
        for cand in (addon_root / "sidecar" / "models.json", source_root / "sidecar" / "models.json"):
            if cand.is_file():
                manifest_path = cand
                break
        if manifest_path is None:
            return {}
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8")).get("models") or {}
        except Exception:
            return {}
        root = Path(model_dir or settings.get("modelDirectory") or "")
        result: dict = {}
        for tier, info in manifest.items():
            folder = root / tier
            files_spec = info.get("files") or {}
            total_size = sum(int(m.get("size") or 0) for m in files_spec.values())
            missing = []
            corrupted = []
            present = 0
            for rel, m in files_spec.items():
                p = folder / rel
                if not p.is_file():
                    missing.append(rel)
                else:
                    sz = p.stat().st_size
                    present += sz
                    if sz != int(m.get("size") or 0):
                        corrupted.append(rel)
            valid = (not missing) and (not corrupted)
            reason = f"缺少 {len(missing)} 个文件" if missing else (f"{len(corrupted)} 个文件大小不符" if corrupted else "")
            result[tier] = {
                "tier": tier,
                "displayName": info.get("displayName", tier),
                "version": info.get("version", ""),
                "runtime": info.get("runtime", ""),
                "runtimeReady": False,
                "valid": valid,
                "path": str(folder),
                "totalBytes": total_size,
                "presentBytes": present,
                "missing": missing,
                "corrupted": corrupted,
                "reason": reason,
            }
        return result

    def _offline_runtime_status(self, sel) -> dict:
        import shutil
        target = sel.target_dir or (settings.get("recognizerRuntimeDirectory") or "")
        probe_path = Path(target)
        while not probe_path.exists() and probe_path.parent != probe_path:
            probe_path = probe_path.parent
        try:
            disk_free = round(shutil.disk_usage(probe_path).free / (1024 ** 3), 2)
        except Exception:
            disk_free = 0.0
        hw_name = ""
        hw_vram = 0.0
        try:
            creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
            completed = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                stdin=subprocess.DEVNULL, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=3, creationflags=creationflags,
            )
            if completed.returncode == 0 and completed.stdout.strip():
                parts = [p.strip() for p in completed.stdout.strip().splitlines()[0].split(",")]
                if len(parts) >= 2:
                    hw_name = parts[0]
                    hw_vram = round(float(parts[1]) / 1024.0, 2)
        except Exception:
            pass
        if hw_name and hw_vram >= 7.0:
            rec_tiers = ["high"]
            rec_note = f"检测到本机显卡 {hw_name}（{hw_vram:.1f} GiB），硬件推荐高精度档（Qwen3-ASR 1.7B）；"
        elif hw_name and hw_vram >= 4.0:
            rec_tiers = ["medium"]
            rec_note = f"检测到本机显卡 {hw_name}（{hw_vram:.1f} GiB），硬件推荐平衡档（Qwen3-ASR 0.6B）；"
        else:
            rec_tiers = ["low", "vad_neural"]
            rec_note = "未检测到 4 GiB 以上独显，硬件推荐轻量档与神经网络 VAD；"
        return {
            "python": "",
            "pythonVersion": "",
            "pythonBits": 64,
            "uninitialized": True,
            "targetDir": target,
            "strictDirectory": sel.strict_directory,
            "coreReady": False,
            "fullReady": False,
            "cudaReady": False,
            "gpu": {
                "installed": False, "version": "", "cudaBuild": "", "cudaAvailable": False,
                "hardwareDetected": bool(hw_name), "name": hw_name, "vramGiB": hw_vram,
            },
            "diskFreeGiB": disk_free,
            "wheelCacheBytes": 0,
            "packages": {},
            "recommendation": {
                "tiers": rec_tiers,
                "reason": f"{rec_note}目标运行环境目录（{target}）尚未初始化，点击“一键智能部署所选模型”将自动下载独立 Python 3.13.5 并从零搭建。",
                "estimatedBytes": 0,
                "diskFreeGiB": disk_free,
                "enoughDisk": True,
            },
        }

    def refresh_models(self, verify_hash: bool = False) -> None:
        if self._ensure_sidecar(announce_error=False):
            self._sidecar.send(
                make_command(
                    "listModels", request_id=self._next_request_id(),
                    modelDirectory=settings.get("modelDirectory"), verifyHash=verify_hash,
                )
            )
            return
        if self._alive(self._center_dialog):
            self._center_dialog.show_models(self._offline_inspect_models(settings.get("modelDirectory")))

    def download_model(self, tier: str) -> None:
        if self._ensure_sidecar():
            self._sidecar.send(
                make_command(
                    "downloadModel", request_id=self._next_request_id(),
                    tier=tier, modelDirectory=settings.get("modelDirectory"),
                    mirror=settings.get("downloadMirror") or "cn_direct",
                )
            )

    def cancel_model_download(self) -> None:
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(make_command("cancelDownload", request_id=self._next_request_id()))

    def import_model(self, tier: str, path: str) -> None:
        if self._ensure_sidecar():
            self._sidecar.send(
                make_command(
                    "importModel", request_id=self._next_request_id(),
                    tier=tier, path=path, modelDirectory=settings.get("modelDirectory"),
                )
            )

    def refresh_runtime_status(self) -> None:
        if self._ensure_sidecar(announce_error=False):
            self._sidecar.send(make_command("checkRuntime", request_id=self._next_request_id()))
            return
        sel = self.runtime_selection()
        if self._alive(self._center_dialog):
            self._center_dialog.show_runtime_status(self._offline_runtime_status(sel))

    def install_runtime(self, profile: str) -> None:
        if self._ensure_sidecar():
            self._sidecar.send(
                make_command(
                    "installRuntime", request_id=self._next_request_id(),
                    profile=profile, mirror=settings.get("downloadMirror") or "cn_direct",
                )
            )

    def apply_deployment_directories(
        self,
        model_dir: str,
        runtime_dir: str,
        *,
        bootstrap_if_missing: bool = False,
        mirror: str | None = None,
        verify_hash: bool = False,
        on_ready=None,
        announce_change: bool = False,
    ) -> None:
        """在智能部署页即时保存目录；指定运行环境目录严格隔离，部署时若目录无 Python 则从零下载独立 Python 3.13.5 搭建。"""
        model_dir = (model_dir or "").strip()
        runtime_dir = (runtime_dir or "").strip()
        old_model = (settings.get("modelDirectory") or "").strip()
        old_runtime = (settings.get("recognizerRuntimeDirectory") or "").strip()
        runtime_changed = runtime_dir != old_runtime
        updates: dict = {}
        if model_dir != old_model:
            updates["modelDirectory"] = model_dir
        if runtime_changed:
            updates["recognizerRuntimeDirectory"] = runtime_dir
        if mirror:
            updates["downloadMirror"] = mirror
        if updates:
            settings.update(updates)
        active_mirror = settings.get("downloadMirror") or "cn_direct"

        need_switch = runtime_changed or (not (self._sidecar and self._sidecar.running)) or bootstrap_if_missing
        if not need_switch:
            if on_ready is not None:
                on_ready()
            else:
                self.refresh_runtime_status()
                self.refresh_models(verify_hash=verify_hash)
                if announce_change:
                    self.announce("目录已应用，正在刷新本地模型与环境状态")
            return

        import threading
        self._bootstrap_cancel = threading.Event()
        cancel_ev = self._bootstrap_cancel

        def worker():
            try:
                if runtime_changed:
                    clear_runtime_cache()
                    if not self.store.state.is_active:
                        self._close_sidecar()
                sel = self.runtime_selection()
                if not sel.ready and bootstrap_if_missing:
                    target = runtime_dir or sel.target_dir
                    def emit_status(msg: str):
                        if self._alive(self._center_dialog):
                            wx.CallAfter(self._center_dialog.show_deploy_progress, {"stage": "bootstrap", "message": msg})
                    ok, info = bootstrap_standalone_python(
                        target,
                        mirror=active_mirror,
                        on_status=emit_status,
                        cancel_event=cancel_ev,
                    )
                    if info and self._alive(self._center_dialog):
                        wx.CallAfter(self._center_dialog.append_deploy_log, info)
                    if not ok:
                        wx.CallAfter(self._on_deploy_prep_failed, info)
                        return
                    clear_runtime_cache()
                    if not self.store.state.is_active:
                        self._close_sidecar()
                    sel = self.runtime_selection()

                if not sel.ready:
                    def finish_uninit():
                        if not self.ready:
                            return
                        if on_ready is not None:
                            err = "；".join(sel.problems) or sel.sidecar.error or "识别运行环境尚未初始化"
                            self._on_deploy_prep_failed(err)
                            return
                        if self._alive(self._center_dialog):
                            self._center_dialog.show_runtime_status(self._offline_runtime_status(sel))
                            self._center_dialog.show_models(self._offline_inspect_models(settings.get("modelDirectory")))
                        if announce_change:
                            self.announce("已切换到指定运行环境目录；该目录尚未初始化，点击一键智能部署将从零下载独立 Python 并搭建")
                    wx.CallAfter(finish_uninit)
                    return

                def finish_on_ui():
                    if not self.ready:
                        return
                    if on_ready is not None:
                        try:
                            on_ready()
                        except Exception as exc:
                            log.error("Voice Prompter 部署回调执行失败", exc_info=True)
                            self._on_deploy_prep_failed(str(exc))
                    else:
                        self.refresh_runtime_status()
                        self.refresh_models(verify_hash=verify_hash)
                        if announce_change:
                            self.announce("目录已应用，正在检测新目录的运行环境与模型")

                wx.CallAfter(finish_on_ui)
            except Exception as exc:
                log.error("Voice Prompter 准备运行环境线程异常", exc_info=True)
                wx.CallAfter(self._on_deploy_prep_failed, f"准备运行环境异常：{exc}")

        threading.Thread(target=worker, name="VP2ApplyDeployDirs", daemon=True).start()

    def _on_deploy_prep_failed(self, message: str) -> None:
        if self._alive(self._center_dialog):
            self._center_dialog.show_deploy_error(message)
        self.announce(f"准备独立运行环境未完成：{message}")

    def start_smart_deploy(
        self,
        tiers: list[str],
        model_dir: str,
        runtime_dir: str,
        mirror: str | None = None,
    ) -> None:
        """保存页面当前目录与下载源配置；目标目录无 Python 时自动从零搭建独立 Python 3.13.5 + pip，再启动多选一键智能部署。"""
        valid_tiers = {"low", "firered", "vad_neural", "medium", "high", "aligner"}
        selected = [str(t) for t in (tiers or []) if str(t) in valid_tiers]
        if not selected:
            self.announce("请先至少勾选一个需要使用的识别模型")
            return
        if mirror:
            settings.update({"downloadMirror": mirror})
        active_mirror = settings.get("downloadMirror") or "cn_direct"

        def launch():
            if not self._ensure_sidecar():
                self._on_deploy_prep_failed("识别后台未能启动，请检查运行环境目录或重试")
                return
            sent = self._sidecar.send(
                make_command(
                    "smartDeploy",
                    request_id=self._next_request_id(),
                    tiers=selected,
                    modelDirectory=settings.get("modelDirectory"),
                    mirror=active_mirror,
                )
            )
            if not sent:
                self._on_deploy_prep_failed("向识别后台发送部署指令失败，请重试")

        self.apply_deployment_directories(
            model_dir,
            runtime_dir,
            bootstrap_if_missing=True,
            mirror=active_mirror,
            on_ready=launch,
        )

    def clear_deploy_cache(self, model_dir: str, runtime_dir: str) -> None:
        model_dir = (model_dir or "").strip() or (settings.get("modelDirectory") or "")
        runtime_dir = (runtime_dir or "").strip()
        if model_dir != (settings.get("modelDirectory") or "").strip():
            settings.update({"modelDirectory": model_dir})
        if runtime_dir != (settings.get("recognizerRuntimeDirectory") or "").strip():
            settings.update({"recognizerRuntimeDirectory": runtime_dir})
            clear_runtime_cache()

        # 若 Sidecar 正在运行，通过 Sidecar 清理并同步刷新；若运行环境为空/未启动，直接本地离线清理，绝不卡死在无 Python 报错！
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(
                make_command(
                    "clearCache",
                    request_id=self._next_request_id(),
                    modelDirectory=model_dir,
                )
            )
            return

        import threading

        def worker():
            freed, errs = clear_local_deploy_cache(model_dir)
            sel = self.runtime_selection()
            rt_st = self._offline_runtime_status(sel) if not sel.ready else None
            models = self._offline_inspect_models(model_dir)
            if errs:
                msg = f"缓存部分清理失败：{'；'.join(errs)}"
            else:
                msg = f"已清理安装与临时分片缓存，共释放 {freed / (1024 * 1024):.1f} MB 空间"

            def finish_on_ui():
                if not self.ready:
                    return
                if self._alive(self._center_dialog):
                    payload = {"kind": "cache", "freedBytes": freed, "models": models, "message": msg}
                    if rt_st is not None:
                        payload["runtime"] = rt_st
                    self._center_dialog.show_space_cleaned(payload)
                if sel.ready:
                    self.refresh_runtime_status()
                    self.refresh_models()
                self.announce(msg)

            wx.CallAfter(finish_on_ui)

        threading.Thread(target=worker, name="VP2ClearCacheLocal", daemon=True).start()

    def check_runtime_wipe_target(self, runtime_dir: str) -> tuple[bool, str]:
        target = (runtime_dir or "").strip() or str(DEFAULT_MANAGED_RUNTIME_DIR)
        return check_wipe_safety(target)

    def wipe_runtime_env(self, model_dir: str, runtime_dir: str) -> None:
        """先安全关闭 Sidecar 释放全部 python/dll 句柄，再彻底清空独立运行环境目录为空文件夹。"""
        if self.store.state.is_active:
            self.announce("请先停止跟随，再清空运行环境目录")
            return
        model_dir = (model_dir or "").strip()
        runtime_dir = (runtime_dir or "").strip()
        target = runtime_dir or str(DEFAULT_MANAGED_RUNTIME_DIR)
        ok_safe, info_safe = check_wipe_safety(target)
        if not ok_safe:
            if self._alive(self._center_dialog):
                self._center_dialog.show_deploy_error(info_safe)
            self.announce(info_safe)
            return

        if model_dir != (settings.get("modelDirectory") or "").strip():
            settings.update({"modelDirectory": model_dir})
        if runtime_dir != (settings.get("recognizerRuntimeDirectory") or "").strip():
            settings.update({"recognizerRuntimeDirectory": runtime_dir})

        import threading
        if self._bootstrap_cancel is not None:
            self._bootstrap_cancel.set()

        def worker():
            self._close_sidecar()
            time.sleep(0.35)
            ok, freed, msg = wipe_runtime_directory(info_safe)
            clear_runtime_cache()
            sel = self.runtime_selection()

            def finish_on_ui():
                if not self.ready:
                    return
                if self._alive(self._center_dialog):
                    if ok:
                        self._center_dialog.show_runtime_status(self._offline_runtime_status(sel))
                        self._center_dialog.show_models(self._offline_inspect_models(settings.get("modelDirectory")))
                        self._center_dialog.show_task_finished(msg)
                    else:
                        self._center_dialog.show_deploy_error(msg)
                self.announce(msg)

            wx.CallAfter(finish_on_ui)

        threading.Thread(target=worker, name="VP2WipeRuntimeDir", daemon=True).start()

    def delete_models(self, tiers: list[str], model_dir: str, runtime_dir: str) -> None:
        valid_tiers = {"low", "firered", "vad_neural", "medium", "high", "aligner"}
        selected = [str(t) for t in (tiers or []) if str(t) in valid_tiers]
        if not selected:
            self.announce("请先勾选要删除的模型")
            return
        model_dir = (model_dir or "").strip() or (settings.get("modelDirectory") or "")
        runtime_dir = (runtime_dir or "").strip()
        if model_dir != (settings.get("modelDirectory") or "").strip():
            settings.update({"modelDirectory": model_dir})
        if runtime_dir != (settings.get("recognizerRuntimeDirectory") or "").strip():
            settings.update({"recognizerRuntimeDirectory": runtime_dir})
            clear_runtime_cache()

        # 若 Sidecar 正在运行，优先由 Sidecar 先释放模型文件句柄再删；若运行环境尚未初始化或未启动，直接本地离线删除！
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(
                make_command(
                    "deleteModels",
                    request_id=self._next_request_id(),
                    tiers=selected,
                    modelDirectory=model_dir,
                )
            )
            return

        import threading

        def worker():
            removed, freed, errs = delete_local_model_tiers(model_dir, selected)
            sel = self.runtime_selection()
            rt_st = self._offline_runtime_status(sel) if not sel.ready else None
            models = self._offline_inspect_models(model_dir)
            if errs:
                msg = f"删除模型遇到文件占用或权限错误：{'；'.join(errs)}"
            elif removed:
                msg = f"已删除 {len(removed)} 个模型（{', '.join(removed)}），共释放 {freed / (1024 * 1024):.1f} MB 空间"
            else:
                msg = "所选模型尚未下载，无需删除"

            def finish_on_ui():
                if not self.ready:
                    return
                if self._alive(self._center_dialog):
                    if errs:
                        self._center_dialog.show_deploy_error(msg)
                        self._center_dialog.show_models(models)
                    else:
                        payload = {"kind": "models", "tiers": removed, "freedBytes": freed, "models": models, "message": msg}
                        if rt_st is not None:
                            payload["runtime"] = rt_st
                        self._center_dialog.show_space_cleaned(payload)
                if sel.ready:
                    self.refresh_runtime_status()
                    self.refresh_models()
                self.announce(msg)

            wx.CallAfter(finish_on_ui)

        threading.Thread(target=worker, name="VP2DeleteModelsLocal", daemon=True).start()

    def cancel_deploy(self) -> None:
        if self._bootstrap_cancel is not None:
            self._bootstrap_cancel.set()
        if self._sidecar and self._sidecar.running:
            self._sidecar.send(make_command("cancelDeploy", request_id=self._next_request_id()))
        self.announce("已发送取消部署请求，已完成的分片缓存将保留")

    def cancel_runtime_install(self) -> None:
        self.cancel_deploy()

    def open_user_manual(self) -> None:
        root = Path(__file__).resolve().parents[2]
        for rel in ("doc/zh_CN/readme.html", "doc/en/readme.html"):
            p = root / rel
            if p.is_file():
                try:
                    webbrowser.open(p.resolve().as_uri())
                    return
                except Exception:
                    pass
        self.announce("未找到用户手册文件")

    # ---------- 安全卸载（严守 NVDA 退出边界） ----------
    def terminate(self) -> None:
        """绝不对菜单或弹窗调用 Remove/Destroy，避免 NVDA 退出时发生 0xc0000374 堆损坏。"""
        self.ready = False
        self._speech_token += 1
        self._announce_token += 1
        for timer in list(self._pending_timers):
            try:
                timer.Stop()
            except Exception:
                pass
        self._pending_timers.clear()
        for timer in (self._ui_timer, self._clip_timer):
            try:
                timer.Stop()
            except Exception:
                pass
        try:
            gui.mainFrame.Unbind(wx.EVT_TIMER, handler=self._on_tick, source=self._ui_timer)
            gui.mainFrame.Unbind(wx.EVT_TIMER, handler=self._on_clipboard_tick, source=self._clip_timer)
        except Exception:
            pass
        try:
            self.menu_view.detach()
        except Exception:
            pass
        try:
            self.clipboard.clear_private_state()
        except Exception:
            pass
        self._close_sidecar()
        self.voice.close()
        self._settings_dialog = None
        self._center_dialog = None
        self._song_dialog = None
        self.document = None
        self.command_layer.leave()
        log.info("Voice Prompter 0.1.0 已卸载")
