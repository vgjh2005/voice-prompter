"""Voice Prompter 2.0 多标签无障碍设置对话框。

严格使用 NVDA 官方 `gui.guiHelper.BoxSizerHelper.addLabeledControl` 与
`gui.nvdaControls.SelectOnFocusSpinCtrl`（小数秒数改用标准组合框），
并为每个控件与子控件同步设置可读名称，确保 Tab 切换时 100% 控件均能完整朗读名称与值。
"""
from __future__ import annotations

import json
import re
import threading
import wx
from gui import guiHelper, nvdaControls

from .. import settings
from ..config import (
    BACKEND_LABELS,
    DEFAULT_VOICE_COMMANDS,
    EAR_CHANNEL_LABELS,
    LANGUAGE_LABELS,
    LENGTH_LABELS,
    MODE_LABELS,
    PRESET_LABELS,
    COMPUTE_DEVICE_LABELS,
    TIER_LABELS,
    TIMING_LABELS,
    VOICE_COMMAND_LABELS,
)
from ..services.voice import available_synths, split_voice

_MNEMONIC_RE = re.compile(r"\(&[A-Za-z0-9]\)|&")


def _clean_name(label: str) -> str:
    return _MNEMONIC_RE.sub("", label or "").rstrip("：:").strip()


def _set_a11y_name(ctrl: wx.Window, label: str) -> None:
    name = _clean_name(label)
    if not name:
        return
    try:
        ctrl.SetName(name)
    except Exception:
        pass
    for child in getattr(ctrl, "GetChildren", lambda: ())():
        try:
            child.SetName(name)
        except Exception:
            pass


def _choice_keys(mapping: dict[str, str]) -> tuple[list[str], list[str]]:
    keys = list(mapping.keys())
    return keys, [mapping[k] for k in keys]


def _nearest_float_index(values: tuple[float, ...], current: float) -> int:
    return min(range(len(values)), key=lambda i: abs(values[i] - float(current)))


MARGIN_VALUES = (0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0)
MIN_LA_VALUES = (0.8, 1.0, 1.2, 1.4, 1.8, 2.2, 2.6, 3.0, 3.5, 4.0)
MAX_LA_VALUES = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0)
INTERLUDE_VALUES = (4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 15.0, 20.0)
STALL_WAIT_VALUES = (1.2, 1.5, 1.8, 2.0, 2.5, 3.0, 4.0)


class SettingsDialog(wx.Dialog):
    def __init__(self, parent, controller):
        super().__init__(
            parent,
            title="Voice Prompter 设置",
            size=(800, 640),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self._ctrl = controller
        self._closed = False
        self._synths = available_synths()
        self._synth_ids = [""] + [s.identifier for s in self._synths]
        self._synth_labels = ["（跟随当前 NVDA 语音接口）"] + [f"{s.label} ({s.identifier})" for s in self._synths]
        self._voice_cache: dict[str, list] = {}
        self._driver_profiles: dict[str, dict] = settings.get_voice_driver_profiles()
        self._vcmd_entries: list[tuple[str, str]] = []
        self._vcmd_values: dict[str, list[str]] = {}
        self._vcmd_defaults: dict[str, list[str]] = {}
        self._vcmd_selected_key: str = ""
        self._vcmd_updating: bool = False
        self._wasapi_devices: list[dict] = []
        self._asio_drivers: list[dict] = []
        self._output_devices: list[dict] = [{"id": "default", "name": "跟随 NVDA 默认输出设备"}]

        main_sizer = wx.BoxSizer(wx.VERTICAL)
        self.notebook = wx.Notebook(self)
        self.notebook.SetName("Voice Prompter 设置分组")
        self._build_general_page()
        self._build_singing_page()
        self._build_voice_page()
        self._build_audio_page()
        self._build_voice_commands_page()
        main_sizer.Add(self.notebook, 1, wx.EXPAND | wx.ALL, 8)

        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        center_btn = wx.Button(self, label="打开语音识别与模型管理(&R)…")
        center_btn.Bind(wx.EVT_BUTTON, lambda _e: self._ctrl.open_recognition_center(parent=self))
        btn_row.Add(center_btn, 0, wx.RIGHT, 8)
        btn_row.AddStretchSpacer()
        ok_btn = wx.Button(self, wx.ID_ANY, label="保存并应用(&O)")
        ok_btn.SetDefault()
        ok_btn.Bind(wx.EVT_BUTTON, self._on_save)
        cancel_btn = wx.Button(self, wx.ID_ANY, label="取消(&C)")
        cancel_btn.Bind(wx.EVT_BUTTON, lambda _e: self.Close())
        btn_row.Add(ok_btn, 0, wx.RIGHT, 8)
        btn_row.Add(cancel_btn, 0)
        main_sizer.Add(btn_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        self.SetSizer(main_sizer)
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        self.CenterOnScreen()

        wx.CallAfter(self._request_device_lists)
        wx.CallAfter(self._load_initial_voices)

    def _on_char_hook(self, event) -> None:
        if event.GetKeyCode() == wx.WXK_ESCAPE:
            self.Close()
            return
        event.Skip()

    def _on_close(self, _event) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._ctrl.on_settings_closed(self)
        except Exception:
            pass
        self.Destroy()

    @staticmethod
    def _add_choice(helper: guiHelper.BoxSizerHelper, label: str, choices: list[str], keys: list[str], current: str) -> wx.Choice:
        ctrl = helper.addLabeledControl(label, wx.Choice, choices=choices)
        idx = keys.index(current) if current in keys else 0
        ctrl.SetSelection(idx)
        _set_a11y_name(ctrl, label)
        return ctrl

    @staticmethod
    def _add_float_choice(helper: guiHelper.BoxSizerHelper, label: str, values: tuple[float, ...], current: float, rec: float) -> wx.Choice:
        labels = [f"{v:g} 秒（推荐）" if abs(v - rec) < 1e-6 else f"{v:g} 秒" for v in values]
        ctrl = helper.addLabeledControl(label, wx.Choice, choices=labels)
        ctrl.SetSelection(_nearest_float_index(values, current))
        _set_a11y_name(ctrl, label)
        return ctrl

    def _add_dir_picker(self, helper: guiHelper.BoxSizerHelper, label: str, value: str, browse_title: str, browse_label: str) -> wx.TextCtrl:
        ctrl = helper.addLabeledControl(label, wx.TextCtrl, value=value)
        _set_a11y_name(ctrl, label)
        btn = helper.addItem(wx.Button(helper.sizer.GetContainingWindow() or self, label=browse_label))
        btn.Bind(wx.EVT_BUTTON, lambda _e: self._browse_dir(ctrl, browse_title))
        return ctrl

    # ---------- Page 1: 常规与匹配 ----------
    def _build_general_page(self) -> None:
        page = wx.Panel(self.notebook)
        helper = guiHelper.BoxSizerHelper(page, orientation=wx.VERTICAL)

        self._mode_keys, mode_labels = _choice_keys(MODE_LABELS)
        self.mode_choice = self._add_choice(helper, "默认工作模式(&M)：", mode_labels, self._mode_keys, settings.get("mode"))

        self._lang_keys, lang_labels = _choice_keys(self._ctrl.language_packs.language_choices())
        self.lang_choice = self._add_choice(helper, "识别语言(&L)：", lang_labels, self._lang_keys, settings.get("language"))

        lang_mgr_btn = helper.addItem(wx.Button(page, label="管理扩展语言与配套文件（自定义语言/同音表/音素表/专属音色）(&A)…"))
        lang_mgr_btn.Bind(wx.EVT_BUTTON, lambda _e: self._ctrl.open_language_packs(parent=self, on_changed=self._refresh_language_choices))

        self._preset_keys, preset_labels = _choice_keys(PRESET_LABELS)
        self.preset_choice = self._add_choice(helper, "匹配容错预设(&P)：", preset_labels, self._preset_keys, settings.get("matchPreset"))

        self._timing_keys, timing_labels = _choice_keys(TIMING_LABELS)
        self.timing_choice = self._add_choice(helper, "人声提词触发时机(&T)：", timing_labels, self._timing_keys, settings.get("promptTiming"))

        self._length_keys, length_labels = _choice_keys(LENGTH_LABELS)
        self.length_choice = self._add_choice(helper, "提词句长策略(&N)：", length_labels, self._length_keys, settings.get("promptLength"))

        self.phonetic_cb = helper.addItem(wx.CheckBox(page, label="启用字面与拼音、粤语近音混合模糊匹配（推荐，大幅防同音错字卡句）(&H)"))
        self.phonetic_cb.SetValue(bool(settings.get("phoneticMatching")))

        self.rate_follow_cb = helper.addItem(wx.CheckBox(page, label="演讲模式下自动跟随演讲语速微调提词语速(&F)"))
        self.rate_follow_cb.SetValue(bool(settings.get("followSpeakingRate")))

        self.sticky_cb = helper.addItem(wx.CheckBox(page, label="粘滞提词命令层（执行一次命令后保持激活，按 Escape 退出）(&K)"))
        self.sticky_cb.SetValue(bool(settings.get("commandLayerSticky")))

        self.clip_cb = helper.addItem(wx.CheckBox(page, label="开启剪贴板自动监视（非跟随时自动载入复制的新文本）(&B)"))
        self.clip_cb.SetValue(bool(settings.get("clipboardMonitor")))

        self.stall_cb = helper.addItem(wx.CheckBox(page, label="句内忘词/卡壳自动提醒（当前句读到一半停住时，及时续报未读完部分）(&W)"))
        self.stall_cb.SetValue(bool(settings.get("stallReminderEnabled")))

        self.stall_wait_choice = self._add_float_choice(
            helper, "忘词卡壳提醒等待时间：", STALL_WAIT_VALUES, settings.get("stallReminderSeconds"), 2.0,
        )

        self.restore_cb = helper.addItem(wx.CheckBox(page, label="NVDA 启动时提示恢复上次文稿会话(&S)"))
        self.restore_cb.SetValue(bool(settings.get("restoreSession")))

        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        page.SetSizer(outer)
        self.notebook.AddPage(page, "常规与匹配")

    # ---------- Page 2: 唱歌提前提词与哼唱识曲 ----------
    def _build_singing_page(self) -> None:
        page = wx.ScrolledWindow(self.notebook, style=wx.VSCROLL)
        page.SetScrollRate(0, 16)
        helper = guiHelper.BoxSizerHelper(page, orientation=wx.VERTICAL)

        self.margin_choice = self._add_float_choice(
            helper, "念完提词后的吸气反应余量(&A)：", MARGIN_VALUES, settings.get("lookaheadMarginSeconds"), 0.2,
        )
        self.min_la_choice = self._add_float_choice(
            helper, "最短提前量(&I)：", MIN_LA_VALUES, settings.get("minLookaheadSeconds"), 0.8,
        )
        self.max_la_choice = self._add_float_choice(
            helper, "最长提前量(&X)：", MAX_LA_VALUES, settings.get("maxLookaheadSeconds"), 2.0,
        )
        self.interlude_choice = self._add_float_choice(
            helper, "长间奏判定间隔(&G)：", INTERLUDE_VALUES, settings.get("interludeThresholdSeconds"), 7.0,
        )

        self.lyrics_dir_ctrl = helper.addLabeledControl(
            "本地歌词曲库目录(&D)：", wx.TextCtrl, value=str(settings.get("lyricsDirectory") or ""), size=(420, -1),
        )
        _set_a11y_name(self.lyrics_dir_ctrl, "本地歌词曲库目录")
        lyrics_browse = helper.addItem(wx.Button(page, label="浏览本地歌词曲库目录…"))
        lyrics_browse.Bind(wx.EVT_BUTTON, lambda _e: self._browse_dir(self.lyrics_dir_ctrl, "选择本地歌词曲库目录"))

        self.smtc_cb = helper.addItem(wx.CheckBox(page, label="伴奏模式自动同步播放进度（支持 MPC-HC 原生追踪及网易云/QQ音乐等 SMTC 播放器）(&W)"))
        self.smtc_cb.SetValue(bool(settings.get("syncWithSystemMedia")))

        self.beep_cb = helper.addItem(wx.CheckBox(page, label="前奏或长间奏开唱前 1 秒播放柔和进唱提示音（遵循单耳输出设置）(&P)"))
        self.beep_cb.SetValue(bool(settings.get("interludeCueBeep")))

        self.online_lyrics_cb = helper.addItem(wx.CheckBox(page, label="允许联网搜索 LRC 歌词并自动缓存到本地曲库（关闭则仅离线查本地曲库）(&N)"))
        self.online_lyrics_cb.SetValue(bool(settings.get("allowOnlineLyrics")))

        acr_box = wx.StaticBoxSizer(wx.VERTICAL, page, "纯哼唱与伴奏指纹识曲（ACRCloud，选填）")
        acr_helper = guiHelper.BoxSizerHelper(page, sizer=acr_box)
        self.acr_host_ctrl = acr_helper.addLabeledControl(
            "ACRCloud 服务地址 Host（例如 identify-cn-north-1.acrcloud.cn）：",
            wx.TextCtrl, value=str(settings.get("acrHost") or ""), size=(360, -1),
        )
        _set_a11y_name(self.acr_host_ctrl, "ACRCloud 服务地址 Host")
        self.acr_key_ctrl = acr_helper.addLabeledControl(
            "ACRCloud Access Key：",
            wx.TextCtrl, value=str(settings.get("acrAccessKey") or ""), size=(360, -1),
        )
        _set_a11y_name(self.acr_key_ctrl, "ACRCloud Access Key")
        self.acr_secret_ctrl = acr_helper.addLabeledControl(
            "ACRCloud Access Secret：",
            wx.TextCtrl, value=str(settings.get("acrAccessSecret") or ""), style=wx.TE_PASSWORD, size=(360, -1),
        )
        _set_a11y_name(self.acr_secret_ctrl, "ACRCloud Access Secret")
        helper.addItem(acr_box, flag=wx.EXPAND)

        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        page.SetSizer(outer)
        self.notebook.AddPage(page, "唱歌与提前提词")

    # ---------- Page 3: 独立语音与单耳耳返 ----------
    def _build_voice_page(self) -> None:
        page = wx.ScrolledWindow(self.notebook, style=wx.VSCROLL)
        page.SetScrollRate(0, 16)
        helper = guiHelper.BoxSizerHelper(page, orientation=wx.VERTICAL)

        zh_box = wx.StaticBoxSizer(wx.VERTICAL, page, "普通话独立提词语音")
        self.zh_controls = self._build_lang_voice_controls(
            page, zh_box, "zh", "普通话",
            settings.get("promptVoice"), settings.get("promptRate"), settings.get("promptPitch"), settings.get("promptVolume"),
            rate_mnemonic="R", pitch_mnemonic="H",
        )
        helper.addItem(zh_box, flag=wx.EXPAND)

        yue_box = wx.StaticBoxSizer(wx.VERTICAL, page, "粤语独立提词语音")
        self.yue_controls = self._build_lang_voice_controls(
            page, yue_box, "yue", "粤语",
            settings.get("promptVoiceYue"), settings.get("promptRateYue"), settings.get("promptPitchYue"), settings.get("promptVolumeYue"),
            rate_mnemonic="D", pitch_mnemonic="N",
        )
        helper.addItem(yue_box, flag=wx.EXPAND)

        out_box = wx.StaticBoxSizer(wx.VERTICAL, page, "提词输出设备与单耳耳返（兼容全部 64/32 位 NVDA 语音库）")
        out_helper = guiHelper.BoxSizerHelper(page, sizer=out_box)
        self.output_dev_choice = out_helper.addLabeledControl(
            "提词音频输出设备(&U)：", wx.Choice, choices=["跟随 NVDA 默认输出设备"],
        )
        self.output_dev_choice.SetSelection(0)
        _set_a11y_name(self.output_dev_choice, "提词音频输出设备")

        self._ear_keys, ear_labels = _choice_keys(EAR_CHANNEL_LABELS)
        self.ear_choice = self._add_choice(out_helper, "单耳耳返声道(&E)：", ear_labels, self._ear_keys, settings.get("promptEarChannel"))
        helper.addItem(out_box, flag=wx.EXPAND)

        ext_voice_btn = helper.addItem(wx.Button(page, label="配置扩展语言的专属提词语音与配套文件(&L)…"))
        ext_voice_btn.Bind(wx.EVT_BUTTON, lambda _e: self._ctrl.open_language_packs(parent=self, on_changed=self._refresh_language_choices))

        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        page.SetSizer(outer)
        self.notebook.AddPage(page, "声音与耳返")

    def _build_lang_voice_controls(
        self, parent, box, lang: str, prefix: str, current_ident: str,
        rate: int, pitch: int, volume: int, rate_mnemonic: str, pitch_mnemonic: str,
    ) -> dict:
        helper = guiHelper.BoxSizerHelper(parent, sizer=box)
        cur_driver, cur_voice = split_voice(current_ident or "")

        driver_label = f"{prefix}语音接口："
        driver_choice = helper.addLabeledControl(driver_label, wx.Choice, choices=self._synth_labels)
        driver_choice.SetSelection(self._synth_ids.index(cur_driver) if cur_driver in self._synth_ids else 0)
        _set_a11y_name(driver_choice, driver_label)

        voice_label = f"{prefix}音色："
        voice_choice = helper.addLabeledControl(voice_label, wx.Choice, choices=["（正在读取或默认）"])
        voice_choice.SetSelection(0)
        _set_a11y_name(voice_choice, voice_label)

        rate_label = f"{prefix}语速(&{rate_mnemonic})："
        rate_spin = helper.addLabeledControl(rate_label, nvdaControls.SelectOnFocusSpinCtrl, min=0, max=100, initial=int(rate))
        _set_a11y_name(rate_spin, rate_label)

        pitch_label = f"{prefix}语调(&{pitch_mnemonic})："
        pitch_spin = helper.addLabeledControl(pitch_label, nvdaControls.SelectOnFocusSpinCtrl, min=0, max=100, initial=int(pitch))
        _set_a11y_name(pitch_spin, pitch_label)

        vol_label = f"{prefix}音量："
        vol_spin = helper.addLabeledControl(vol_label, nvdaControls.SelectOnFocusSpinCtrl, min=0, max=100, initial=int(volume))
        _set_a11y_name(vol_spin, vol_label)

        preview_btn = helper.addItem(wx.Button(box.GetStaticBox(), label=f"试听{prefix}提词语音"))
        default_rate = int(settings.DEFAULTS["promptRateYue"] if lang == "yue" else settings.DEFAULTS["promptRate"])
        default_pitch = int(settings.DEFAULTS["promptPitchYue"] if lang == "yue" else settings.DEFAULTS["promptPitch"])
        default_volume = int(settings.DEFAULTS["promptVolumeYue"] if lang == "yue" else settings.DEFAULTS["promptVolume"])
        controls = {
            "lang": lang,
            "driver": driver_choice,
            "current_driver": cur_driver,
            "voice": voice_choice,
            "voice_ids": [""],
            "voices_loaded_for": "",
            "pending_voice": cur_voice,
            "rate": rate_spin,
            "pitch": pitch_spin,
            "volume": vol_spin,
            "default_rate": default_rate,
            "default_pitch": default_pitch,
            "default_volume": default_volume,
            "_updating": False,
        }
        if cur_driver:
            settings.set_voice_driver_profile_in_map(
                self._driver_profiles,
                cur_driver,
                voice=cur_voice,
                rate=int(rate),
                pitch=int(pitch),
                volume=int(volume),
                lang=lang,
            )
        driver_choice.Bind(wx.EVT_CHOICE, lambda _e, c=controls: self._on_driver_changed(c))
        voice_choice.Bind(wx.EVT_CHOICE, lambda _e, c=controls: self._on_voice_param_changed(c))
        for spin in (rate_spin, pitch_spin, vol_spin):
            spin.Bind(wx.EVT_SPINCTRL, lambda _e, c=controls: self._on_voice_param_changed(c))
            spin.Bind(wx.EVT_TEXT, lambda e, c=controls: self._on_spin_text(e, c))
            spin.Bind(wx.EVT_KILL_FOCUS, lambda e, c=controls: (self._on_voice_param_changed(c), e.Skip()))
        preview_btn.Bind(wx.EVT_BUTTON, lambda _e, c=controls: self._preview_voice(c))
        return controls

    def _on_spin_text(self, event, controls: dict) -> None:
        txt = (event.GetString() if hasattr(event, "GetString") else "").strip()
        if txt.isdigit():
            self._on_voice_param_changed(controls)
        event.Skip()

    @staticmethod
    def _read_spin_int(spin, fallback: int) -> int:
        try:
            return max(0, min(100, int(spin.GetValue())))
        except Exception:
            return max(0, min(100, int(fallback)))

    def _resolve_control_voice_id(self, controls: dict, driver: str) -> str:
        if not driver:
            return ""
        if controls.get("voices_loaded_for") == driver:
            sel_v = controls["voice"].GetSelection()
            if 0 <= sel_v < len(controls["voice_ids"]) and controls["voice_ids"][sel_v]:
                return str(controls["voice_ids"][sel_v])
        return str(controls.get("pending_voice") or "")

    def _on_voice_param_changed(self, controls: dict) -> None:
        if self._closed or controls.get("_updating"):
            return
        drv = controls.get("current_driver", "")
        if not drv:
            return
        if controls.get("voices_loaded_for") == drv:
            sel_v = controls["voice"].GetSelection()
            if 0 <= sel_v < len(controls["voice_ids"]) and controls["voice_ids"][sel_v]:
                controls["pending_voice"] = str(controls["voice_ids"][sel_v])
        self._snapshot_driver_profile(controls, driver_override=drv)

    def _snapshot_driver_profile(self, controls: dict, driver_override: str | None = None) -> None:
        drv = controls.get("current_driver", "") if driver_override is None else driver_override
        if not drv:
            return
        vid = self._resolve_control_voice_id(controls, drv)
        settings.set_voice_driver_profile_in_map(
            self._driver_profiles,
            drv,
            voice=vid,
            rate=self._read_spin_int(controls["rate"], controls.get("default_rate", 58)),
            pitch=self._read_spin_int(controls["pitch"], controls.get("default_pitch", 50)),
            volume=self._read_spin_int(controls["volume"], controls.get("default_volume", 100)),
            lang=controls["lang"],
        )

    def _on_driver_changed(self, controls: dict) -> None:
        old_driver = controls.get("current_driver", "")
        self._snapshot_driver_profile(controls, driver_override=old_driver)
        sel = controls["driver"].GetSelection()
        new_driver = self._synth_ids[sel] if 0 <= sel < len(self._synth_ids) else ""
        controls["current_driver"] = new_driver
        controls["voices_loaded_for"] = ""
        controls["voice_ids"] = [""]
        saved = settings.get_voice_driver_profile(new_driver, lang=controls["lang"], profiles=self._driver_profiles)
        controls["_updating"] = True
        try:
            if saved:
                controls["pending_voice"] = str(saved.get("voice") or "")
                controls["rate"].SetValue(max(0, min(100, int(saved.get("rate", controls["default_rate"])))))
                controls["pitch"].SetValue(max(0, min(100, int(saved.get("pitch", controls["default_pitch"])))))
                controls["volume"].SetValue(max(0, min(100, int(saved.get("volume", controls["default_volume"])))))
            else:
                controls["pending_voice"] = ""
                controls["rate"].SetValue(int(controls["default_rate"]))
                controls["pitch"].SetValue(int(controls["default_pitch"]))
                controls["volume"].SetValue(int(controls["default_volume"]))
        finally:
            controls["_updating"] = False
        self._load_voices_for_controls(controls)

    def _refresh_language_choices(self) -> None:
        if self._closed:
            return
        cur = self._pick_key(self.lang_choice, self._lang_keys, settings.get("language"))
        self._lang_keys, lang_labels = _choice_keys(self._ctrl.language_packs.language_choices())
        self.lang_choice.Set(lang_labels)
        idx = self._lang_keys.index(cur) if cur in self._lang_keys else 0
        self.lang_choice.SetSelection(idx)

    def _load_initial_voices(self) -> None:
        self._load_voices_for_controls(self.zh_controls)
        self._load_voices_for_controls(self.yue_controls)

    def _load_voices_for_controls(self, controls: dict) -> None:
        sel = controls["driver"].GetSelection()
        driver = self._synth_ids[sel] if 0 <= sel < len(self._synth_ids) else ""
        controls["voices_loaded_for"] = ""
        controls["voice_ids"] = [""]
        if not driver:
            controls["voice"].Set(["（跟随当前 NVDA 音色）"])
            controls["voice"].SetSelection(0)
            return
        if driver in self._voice_cache:
            self._apply_voice_list(controls, driver, self._voice_cache[driver])
            return
        controls["voice"].Set(["（正在读取音色列表…）"])
        controls["voice"].SetSelection(0)
        out_dev = self._selected_output_device()

        def worker():
            try:
                voices = self._ctrl.voice.list_voices_for_driver(driver, output_device=out_dev)
            except Exception:
                voices = []
            wx.CallAfter(self._on_voices_loaded, controls, driver, voices)

        threading.Thread(target=worker, daemon=True).start()

    def _on_voices_loaded(self, controls: dict, driver: str, voices: list) -> None:
        if self._closed:
            return
        self._voice_cache[driver] = voices
        sel = controls["driver"].GetSelection()
        cur_driver = self._synth_ids[sel] if 0 <= sel < len(self._synth_ids) else ""
        if cur_driver == driver:
            self._apply_voice_list(controls, driver, voices)

    def _apply_voice_list(self, controls: dict, driver: str, voices: list) -> None:
        controls["_updating"] = True
        try:
            if not voices:
                controls["voice"].Set(["（默认音色）"])
                controls["voice"].SetSelection(0)
                controls["voice_ids"] = [""]
                controls["voices_loaded_for"] = driver
                return
            ids = [v.voice for v in voices]
            labels = [f"{v.label}" + (f" [{v.language}]" if v.language else "") for v in voices]
            controls["voice_ids"] = ids
            controls["voice"].Set(labels)
            target = controls.get("pending_voice", "")
            idx = ids.index(target) if target in ids else 0
            controls["voice"].SetSelection(idx)
            controls["pending_voice"] = ids[idx]
            controls["voices_loaded_for"] = driver
        finally:
            controls["_updating"] = False

    def _preview_voice(self, controls: dict) -> None:
        self._snapshot_driver_profile(controls)
        ident = self._read_voice_ident(controls)
        sample = "你好，这是普通话独立提词语音试听。" if controls["lang"] == "zh" else "你好，呢个系粤语独立提词语音试听。"
        ear_sel = self.ear_choice.GetSelection()
        ear = self._ear_keys[ear_sel] if 0 <= ear_sel < len(self._ear_keys) else "both"
        self._ctrl.preview_voice(
            identifier=ident,
            text=sample,
            rate=self._read_spin_int(controls["rate"], controls.get("default_rate", 58)),
            pitch=self._read_spin_int(controls["pitch"], controls.get("default_pitch", 50)),
            volume=self._read_spin_int(controls["volume"], controls.get("default_volume", 100)),
            output_device=self._selected_output_device(),
            ear_channel=ear,
        )

    # ---------- Page 4: 音频输入与识别环境 ----------
    def _build_audio_page(self) -> None:
        page = wx.ScrolledWindow(self.notebook, style=wx.VSCROLL)
        page.SetScrollRate(0, 16)
        helper = guiHelper.BoxSizerHelper(page, orientation=wx.VERTICAL)

        self._backend_keys, backend_labels = _choice_keys(BACKEND_LABELS)
        self.backend_choice = self._add_choice(helper, "音频采集接口(&A)：", backend_labels, self._backend_keys, settings.get("audioBackend"))
        self.backend_choice.Bind(wx.EVT_CHOICE, lambda _e: self._sync_backend_controls())

        self.wasapi_choice = helper.addLabeledControl("WASAPI 输入设备(&W)：", wx.Choice, choices=["（系统默认麦克风）"])
        self.wasapi_choice.SetSelection(0)
        _set_a11y_name(self.wasapi_choice, "WASAPI 输入设备")

        self.asio_choice = helper.addLabeledControl("ASIO 驱动(&S)：", wx.Choice, choices=["（未检测到 ASIO 驱动）"])
        self.asio_choice.SetSelection(0)
        self.asio_choice.Bind(wx.EVT_CHOICE, lambda _e: self._refresh_asio_channels())
        _set_a11y_name(self.asio_choice, "ASIO 驱动")

        self.asio_channel_choice = helper.addLabeledControl("ASIO 输入通道(&C)：", wx.Choice, choices=["通道 1"])
        self.asio_channel_choice.SetSelection(0)
        _set_a11y_name(self.asio_channel_choice, "ASIO 输入通道")

        self.asio_panel_btn = helper.addItem(wx.Button(page, label="打开 ASIO 驱动控制面板(&P)"))
        self.asio_panel_btn.Bind(wx.EVT_BUTTON, self._on_asio_panel)

        self._vad_keys = ["neural", "adaptive", "speech", "off"]
        vad_labels = [
            "神经网络人声检测 Silero VAD v5（抗强伴奏/弹唱推荐，未下载时自动回退自适应）",
            "自适应防伴奏底噪（零依赖，兼容弹唱与专业声卡）",
            "严格人声静音门控（适合安静演讲）",
            "关闭门控（持续送入识别）",
        ]
        self.vad_choice = self._add_choice(helper, "人声活动检测 VAD(&V)：", vad_labels, self._vad_keys, settings.get("vadMode"))

        self._tier_keys, tier_labels = _choice_keys(TIER_LABELS)
        self.tier_choice = self._add_choice(helper, "识别模型档位(&T)：", tier_labels, self._tier_keys, settings.get("tier"))

        self._dev_keys, dev_labels = _choice_keys(COMPUTE_DEVICE_LABELS)
        self.compute_device_choice = self._add_choice(
            helper, "GGUF 推理设备(&D)：", dev_labels, self._dev_keys, settings.get("computeDevice"),
        )

        self.context_bias_cb = helper.addItem(
            wx.CheckBox(page, label="启用文稿/歌词上下文偏置（Qwen3-ASR 推荐，大幅提升唱词与专有名词识别率）(&B)")
        )
        self.context_bias_cb.SetValue(bool(settings.get("contextBiasing")))

        self.event_filter_cb = helper.addItem(
            wx.CheckBox(page, label="过滤纯伴奏、掌声与笑声引发的短幻听误触（SenseVoice 音频事件门控）(&N)")
        )
        self.event_filter_cb.SetValue(bool(settings.get("filterNonSpeechEvents")))

        helper.addItem(
            wx.StaticText(page, label="提示：本地模型目录、运行环境目录与模型/依赖智能下载已整合至“语音识别与模型管理”页面。")
        )

        refresh_btn = helper.addItem(wx.Button(page, label="刷新音频输入与输出设备列表(&F)"))
        refresh_btn.Bind(wx.EVT_BUTTON, lambda _e: self._request_device_lists())

        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        page.SetSizer(outer)
        self.notebook.AddPage(page, "音频与识别")
        self._sync_backend_controls()

    # ---------- Page 5: 自定义语音命令（精简列表 + 选中即改） ----------
    def _build_voice_commands_page(self) -> None:
        page = wx.Panel(self.notebook)
        helper = guiHelper.BoxSizerHelper(page, orientation=wx.VERTICAL)

        self.vcmd_enable_cb = helper.addItem(
            wx.CheckBox(page, label="启用语音识别关键字命令（用嘴控制翻句、播放器、搜歌与切语种）(&V)")
        )
        self.vcmd_enable_cb.SetValue(bool(settings.get("voiceCommandsEnabled")))

        self.vcmd_follow_cb = helper.addItem(
            wx.CheckBox(page, label="允许在跟随或演唱过程中直接响应语音命令(&F)")
        )
        self.vcmd_follow_cb.SetValue(bool(settings.get("voiceCommandsAllowWhileFollowing")))

        self.vcmd_prefix_ctrl = helper.addLabeledControl(
            "全局防误触前缀（留空则直接说关键字；例如填“小提”后须说“小提+关键字”）(&P)：",
            wx.TextCtrl,
            value=str(settings.get("voiceCommandPrefix") or ""),
            size=(260, -1),
        )
        _set_a11y_name(self.vcmd_prefix_ctrl, "语音命令全局防误触前缀")

        custom_packs = list(self._ctrl.language_packs.custom_packs())
        effective = settings.get_effective_voice_commands(custom_packs)
        self._vcmd_entries = list(VOICE_COMMAND_LABELS)
        self._vcmd_defaults = {k: list(v) for k, v in DEFAULT_VOICE_COMMANDS.items()}
        for pack in custom_packs:
            cmd_key = f"lang_{pack.code}"
            default_cmds = list(pack.switch_commands) if pack.switch_commands else [f"切换到{pack.display_name}", f"切换{pack.display_name}"]
            self._vcmd_defaults[cmd_key] = default_cmds
            self._vcmd_entries.append((cmd_key, f"切换到{pack.display_name}（扩展语言 {pack.code}）"))
        self._vcmd_values = {
            key: list(effective.get(key, self._vcmd_defaults.get(key, [])))
            for key, _lbl in self._vcmd_entries
        }

        split_row = wx.BoxSizer(wx.HORIZONTAL)

        left_col = wx.BoxSizer(wx.VERTICAL)
        left_col.Add(wx.StaticText(page, label="语音命令列表（选择要查看或修改的命令）(&L)："), 0, wx.BOTTOM, 4)
        self.vcmd_list = wx.ListBox(page, style=wx.LB_SINGLE, size=(360, 260))
        _set_a11y_name(self.vcmd_list, "语音命令列表")
        self.vcmd_list.Bind(wx.EVT_LISTBOX, self._on_vcmd_selected)
        left_col.Add(self.vcmd_list, 1, wx.EXPAND)
        split_row.Add(left_col, 3, wx.EXPAND | wx.RIGHT, 12)

        right_col = wx.BoxSizer(wx.VERTICAL)
        self.vcmd_current_label = wx.StaticText(page, label="当前命令：")
        right_col.Add(self.vcmd_current_label, 0, wx.BOTTOM, 6)
        right_col.Add(wx.StaticText(page, label="触发关键字（中英文逗号分隔，留空禁用）(&K)："), 0, wx.BOTTOM, 4)
        self.vcmd_edit_ctrl = wx.TextCtrl(page, style=wx.TE_PROCESS_ENTER, size=(280, -1))
        _set_a11y_name(self.vcmd_edit_ctrl, "当前选中语音命令触发关键字")
        self.vcmd_edit_ctrl.Bind(wx.EVT_TEXT, self._on_vcmd_text_changed)
        self.vcmd_edit_ctrl.Bind(wx.EVT_TEXT_ENTER, self._on_vcmd_apply_one)
        right_col.Add(self.vcmd_edit_ctrl, 0, wx.EXPAND | wx.BOTTOM, 10)

        edit_btns = wx.BoxSizer(wx.HORIZONTAL)
        apply_one_btn = wx.Button(page, label="修改该项(&A)")
        apply_one_btn.Bind(wx.EVT_BUTTON, self._on_vcmd_apply_one)
        edit_btns.Add(apply_one_btn, 0, wx.RIGHT, 8)

        reset_one_btn = wx.Button(page, label="恢复该项默认(&R)")
        reset_one_btn.Bind(wx.EVT_BUTTON, self._on_reset_one_voice_command)
        edit_btns.Add(reset_one_btn, 0)
        right_col.Add(edit_btns, 0, wx.BOTTOM, 12)

        reset_all_btn = wx.Button(page, label="恢复全部默认命令(&D)")
        reset_all_btn.Bind(wx.EVT_BUTTON, self._on_reset_voice_commands)
        right_col.Add(reset_all_btn, 0)
        split_row.Add(right_col, 2, wx.EXPAND)

        helper.addItem(split_row, proportion=1, flag=wx.EXPAND)

        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        page.SetSizer(outer)
        self.notebook.AddPage(page, "语音命令")
        self._refresh_vcmd_list(select_idx=0)

    def _format_vcmd_row(self, key: str, label: str) -> str:
        phrases = self._vcmd_values.get(key, [])
        val_txt = "，".join(phrases) if phrases else "（已禁用）"
        return f"{label}：{val_txt}"

    def _refresh_vcmd_list(self, select_idx: int = 0) -> None:
        self.vcmd_list.Clear()
        for key, label in self._vcmd_entries:
            self.vcmd_list.Append(self._format_vcmd_row(key, label))
        if self._vcmd_entries:
            idx = max(0, min(len(self._vcmd_entries) - 1, select_idx))
            self.vcmd_list.SetSelection(idx)
            self._load_vcmd_into_editor(idx)

    def _load_vcmd_into_editor(self, idx: int) -> None:
        if not (0 <= idx < len(self._vcmd_entries)):
            return
        key, label = self._vcmd_entries[idx]
        self._vcmd_selected_key = key
        self.vcmd_current_label.SetLabel(f"当前命令：{label}")
        self._vcmd_updating = True
        try:
            self.vcmd_edit_ctrl.SetValue("，".join(self._vcmd_values.get(key, [])))
        finally:
            self._vcmd_updating = False

    def _commit_current_vcmd(self) -> None:
        if self._vcmd_updating or not self._vcmd_selected_key:
            return
        key = self._vcmd_selected_key
        phrases = settings.parse_keyword_string(self.vcmd_edit_ctrl.GetValue())
        self._vcmd_values[key] = phrases
        for idx, (k, lbl) in enumerate(self._vcmd_entries):
            if k == key:
                self.vcmd_list.SetString(idx, self._format_vcmd_row(k, lbl))
                break

    def _on_vcmd_selected(self, _event) -> None:
        sel = self.vcmd_list.GetSelection()
        if sel != wx.NOT_FOUND:
            self._load_vcmd_into_editor(sel)

    def _on_vcmd_text_changed(self, _event) -> None:
        self._commit_current_vcmd()

    def _on_vcmd_apply_one(self, _event) -> None:
        self._commit_current_vcmd()
        self._ctrl.announce("已更新当前语音命令，点击保存并应用后生效")

    def _on_reset_one_voice_command(self, _event) -> None:
        key = self._vcmd_selected_key
        if not key:
            return
        self._vcmd_values[key] = list(self._vcmd_defaults.get(key, []))
        sel = self.vcmd_list.GetSelection()
        if sel != wx.NOT_FOUND:
            self._load_vcmd_into_editor(sel)
            lbl = self._vcmd_entries[sel][1]
            self.vcmd_list.SetString(sel, self._format_vcmd_row(key, lbl))
        self._ctrl.announce("已恢复当前命令的默认关键字")

    def _on_reset_voice_commands(self, _event) -> None:
        self.vcmd_prefix_ctrl.SetValue("")
        for key, _lbl in self._vcmd_entries:
            self._vcmd_values[key] = list(self._vcmd_defaults.get(key, []))
        sel = max(0, self.vcmd_list.GetSelection())
        self._refresh_vcmd_list(select_idx=sel)
        self._ctrl.announce("已恢复全部默认语音命令关键字，点击保存后生效")

    def _browse_dir(self, ctrl: wx.TextCtrl, title: str) -> None:
        start = ctrl.GetValue().strip() or ""
        with wx.DirDialog(self, title, defaultPath=start) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                ctrl.SetValue(dlg.GetPath())

    def _sync_backend_controls(self) -> None:
        sel = self.backend_choice.GetSelection()
        backend = self._backend_keys[sel] if 0 <= sel < len(self._backend_keys) else "wasapi"
        is_asio = backend == "asio"
        self.wasapi_choice.Enable(not is_asio)
        self.asio_choice.Enable(is_asio and bool(self._asio_drivers))
        self.asio_channel_choice.Enable(is_asio and bool(self._asio_drivers))
        self.asio_panel_btn.Enable(is_asio and bool(self._asio_drivers))

    def _request_device_lists(self) -> None:
        if not self._closed:
            self._ctrl.request_devices("wasapi")
            self._ctrl.request_devices("asio")
            self._ctrl.request_devices("output")

    def handle_devices(self, event: dict) -> None:
        if self._closed:
            return
        backend = event.get("backend", "")
        devices = event.get("devices") or []
        if backend == "wasapi":
            self._wasapi_devices = [{"id": "", "displayName": "（系统默认麦克风）"}] + list(devices)
            self.wasapi_choice.Set([d.get("displayName") or d.get("name", "") for d in self._wasapi_devices])
            saved = settings.get("wasapiDevice") or ""
            idx = next((i for i, d in enumerate(self._wasapi_devices) if d.get("id") == saved), 0)
            self.wasapi_choice.SetSelection(idx)
        elif backend == "asio":
            self._asio_drivers = list(devices)
            if self._asio_drivers:
                self.asio_choice.Set([d.get("displayName") or d.get("name", "") for d in self._asio_drivers])
                saved = settings.get("asioDevice") or ""
                idx = next((i for i, d in enumerate(self._asio_drivers) if d.get("id") == saved or d.get("name") == saved), 0)
                self.asio_choice.SetSelection(idx)
                self._refresh_asio_channels()
            else:
                self.asio_choice.Set(["（未检测到 ASIO 驱动）"])
                self.asio_choice.SetSelection(0)
            self._sync_backend_controls()
        elif backend == "output":
            self._output_devices = list(devices) or [{"id": "default", "name": "跟随 NVDA 默认输出设备"}]
            self.output_dev_choice.Set([d.get("name", d.get("id", "")) for d in self._output_devices])
            saved = settings.get("promptOutputDevice") or "default"
            idx = next((i for i, d in enumerate(self._output_devices) if d.get("id") == saved), 0)
            self.output_dev_choice.SetSelection(idx)

    def _refresh_asio_channels(self) -> None:
        sel = self.asio_choice.GetSelection()
        if not (0 <= sel < len(self._asio_drivers)):
            self.asio_channel_choice.Set(["通道 1"])
            self.asio_channel_choice.SetSelection(0)
            return
        channels = self._asio_drivers[sel].get("channels") or []
        if not channels:
            self.asio_channel_choice.Set(["通道 1"])
            self.asio_channel_choice.SetSelection(0)
            return
        self.asio_channel_choice.Set([f"{c['index'] + 1}. {c['name']}" for c in channels])
        saved_ch = int(settings.get("asioChannel") or 0)
        self.asio_channel_choice.SetSelection(saved_ch if 0 <= saved_ch < len(channels) else 0)

    def _on_asio_panel(self, _event) -> None:
        sel = self.asio_choice.GetSelection()
        if 0 <= sel < len(self._asio_drivers):
            self._ctrl.open_asio_control_panel(self._asio_drivers[sel].get("id", ""))

    def _selected_output_device(self) -> str:
        sel = self.output_dev_choice.GetSelection()
        if 0 <= sel < len(self._output_devices):
            return str(self._output_devices[sel].get("id", "default"))
        return "default"

    def _read_voice_ident(self, controls: dict) -> str:
        sel_d = controls["driver"].GetSelection()
        driver = self._synth_ids[sel_d] if 0 <= sel_d < len(self._synth_ids) else ""
        if not driver:
            return ""
        vid = self._resolve_control_voice_id(controls, driver)
        return f"{driver}|{vid}"

    @staticmethod
    def _pick_key(choice: wx.Choice, keys: list[str], fallback: str) -> str:
        sel = choice.GetSelection()
        return keys[sel] if 0 <= sel < len(keys) else fallback

    @staticmethod
    def _pick_float(choice: wx.Choice, values: tuple[float, ...], fallback: float) -> float:
        sel = choice.GetSelection()
        return float(values[sel]) if 0 <= sel < len(values) else float(fallback)

    def _on_save(self, _event) -> None:
        wasapi_sel = self.wasapi_choice.GetSelection()
        wasapi_id = self._wasapi_devices[wasapi_sel]["id"] if 0 <= wasapi_sel < len(self._wasapi_devices) else settings.get("wasapiDevice")
        asio_sel = self.asio_choice.GetSelection()
        asio_id = self._asio_drivers[asio_sel]["id"] if 0 <= asio_sel < len(self._asio_drivers) else settings.get("asioDevice")
        asio_ch = max(0, self.asio_channel_choice.GetSelection())

        self._snapshot_driver_profile(self.zh_controls)
        self._snapshot_driver_profile(self.yue_controls)
        self._commit_current_vcmd()
        vcmd_map = {
            key: list(self._vcmd_values.get(key, []))
            for key, _lbl in self._vcmd_entries
        }

        new_values = {
            "mode": self._pick_key(self.mode_choice, self._mode_keys, settings.get("mode")),
            "language": self._pick_key(self.lang_choice, self._lang_keys, settings.get("language")),
            "matchPreset": self._pick_key(self.preset_choice, self._preset_keys, settings.get("matchPreset")),
            "promptTiming": self._pick_key(self.timing_choice, self._timing_keys, settings.get("promptTiming")),
            "promptLength": self._pick_key(self.length_choice, self._length_keys, settings.get("promptLength")),
            "phoneticMatching": self.phonetic_cb.GetValue(),
            "followSpeakingRate": self.rate_follow_cb.GetValue(),
            "commandLayerSticky": self.sticky_cb.GetValue(),
            "clipboardMonitor": self.clip_cb.GetValue(),
            "stallReminderEnabled": self.stall_cb.GetValue(),
            "stallReminderSeconds": self._pick_float(self.stall_wait_choice, STALL_WAIT_VALUES, settings.get("stallReminderSeconds")),
            "restoreSession": self.restore_cb.GetValue(),
            "lookaheadMarginSeconds": self._pick_float(self.margin_choice, MARGIN_VALUES, settings.get("lookaheadMarginSeconds")),
            "minLookaheadSeconds": self._pick_float(self.min_la_choice, MIN_LA_VALUES, settings.get("minLookaheadSeconds")),
            "maxLookaheadSeconds": self._pick_float(self.max_la_choice, MAX_LA_VALUES, settings.get("maxLookaheadSeconds")),
            "interludeThresholdSeconds": self._pick_float(self.interlude_choice, INTERLUDE_VALUES, settings.get("interludeThresholdSeconds")),
            "syncWithSystemMedia": self.smtc_cb.GetValue(),
            "interludeCueBeep": self.beep_cb.GetValue(),
            "allowOnlineLyrics": self.online_lyrics_cb.GetValue(),
            "lyricsDirectory": self.lyrics_dir_ctrl.GetValue().strip(),
            "acrHost": self.acr_host_ctrl.GetValue().strip(),
            "acrAccessKey": self.acr_key_ctrl.GetValue().strip(),
            "acrAccessSecret": self.acr_secret_ctrl.GetValue().strip(),
            "promptVoice": self._read_voice_ident(self.zh_controls),
            "promptRate": int(self.zh_controls["rate"].GetValue()),
            "promptPitch": int(self.zh_controls["pitch"].GetValue()),
            "promptVolume": int(self.zh_controls["volume"].GetValue()),
            "promptVoiceYue": self._read_voice_ident(self.yue_controls),
            "promptRateYue": int(self.yue_controls["rate"].GetValue()),
            "promptPitchYue": int(self.yue_controls["pitch"].GetValue()),
            "promptVolumeYue": int(self.yue_controls["volume"].GetValue()),
            "promptOutputDevice": self._selected_output_device(),
            "promptEarChannel": self._pick_key(self.ear_choice, self._ear_keys, settings.get("promptEarChannel")),
            "voiceDriverProfiles": json.dumps(self._driver_profiles, ensure_ascii=False, separators=(",", ":")),
            "voiceCommandsEnabled": self.vcmd_enable_cb.GetValue(),
            "voiceCommandPrefix": self.vcmd_prefix_ctrl.GetValue().strip(),
            "voiceCommandsAllowWhileFollowing": self.vcmd_follow_cb.GetValue(),
            "voiceCommands": json.dumps(vcmd_map, ensure_ascii=False, separators=(",", ":")),
            "audioBackend": self._pick_key(self.backend_choice, self._backend_keys, settings.get("audioBackend")),
            "wasapiDevice": wasapi_id,
            "asioDevice": asio_id,
            "asioChannel": asio_ch,
            "vadMode": self._pick_key(self.vad_choice, self._vad_keys, settings.get("vadMode")),
            "contextBiasing": self.context_bias_cb.GetValue(),
            "filterNonSpeechEvents": self.event_filter_cb.GetValue(),
            "tier": self._pick_key(self.tier_choice, self._tier_keys, settings.get("tier")),
            "computeDevice": self._pick_key(self.compute_device_choice, self._dev_keys, settings.get("computeDevice")),
        }
        try:
            self._ctrl.apply_settings(new_values)
        finally:
            self.Close()
