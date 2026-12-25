"""Voice Prompter 2.0 扩展语言与配套文件管理对话框（100% NVDA 无障碍）。

允许用户在保留默认“普通话/粤语（默认允许混英语）”的前提下，自由新增、编辑、导入、导出自定义语言包：
- 每个扩展语言对应 `<languagesDirectory>/<code>/language.json` 与可选配套文件：
  * `homophones.txt` / `.json`（同音/近音字词表）
  * `phonetic_map.tsv` / `.json`（字符/词 -> 音素读音映射表）
- 每个扩展语言均可单独配置：ASR 映射（Qwen3-ASR / SenseVoice / FireRed / Aligner）、混英开关、
  免手语音切换指令，以及专属独立提词语音（接口、音色、语速、语调、音量与试听）。
"""
from __future__ import annotations

import os
import threading
import wx
from gui import guiHelper, nvdaControls

from .. import settings
from ..core.language_packs import (
    LANGUAGE_TEMPLATES,
    LanguagePack,
    validate_language_code,
)
from ..services.voice import available_synths, split_voice


def _set_name(ctrl: wx.Window, name: str) -> None:
    try:
        ctrl.SetName(name)
    except Exception:
        pass
    for child in getattr(ctrl, "GetChildren", lambda: ())():
        try:
            child.SetName(name)
        except Exception:
            pass


_SCRIPT_CHOICES = (
    ("cjk", "中文 / 方言（CJK 汉字）"),
    ("latin", "英语 / 拉丁字母"),
    ("kana", "日语（自动片假名转平假名）"),
    ("hangul", "韩语（谚文音素拆解）"),
    ("mixed", "混合脚本"),
)

_SENSEVOICE_CHOICES = (
    ("auto", "自动检测（auto）"),
    ("zh", "普通话（zh）"),
    ("yue", "粤语（yue）"),
    ("en", "英语（en）"),
    ("ja", "日语（ja）"),
    ("ko", "韩语（ko）"),
)

_FIRERED_CHOICES = (
    ("auto", "自动自适应（适合中文/方言/中英）"),
    ("zh", "中文普通话"),
    ("unsupported", "不适用（纯外语如日韩等）"),
)

_ALIGNER_CHOICES = (
    ("", "不支持离线打轴"),
    ("Chinese", "Chinese（中文/方言）"),
    ("Cantonese", "Cantonese（粤语）"),
    ("English", "English（英语）"),
    ("Japanese", "Japanese（日语）"),
    ("Korean", "Korean（韩语）"),
    ("French", "French（法语）"),
    ("German", "German（德语）"),
    ("Spanish", "Spanish（西班牙语）"),
    ("Portuguese", "Portuguese（葡萄牙语）"),
    ("Italian", "Italian（意大利语）"),
    ("Russian", "Russian（俄语）"),
)


class LanguagePackEditorDialog(wx.Dialog):
    """新增或编辑单个扩展语言及其配套文件与专属语音的模态编辑对话框。"""

    def __init__(self, parent, controller, existing: LanguagePack | None = None):
        title = f"编辑扩展语言 — {existing.display_name}（{existing.code}）" if existing else "新增扩展语言与配套文件"
        super().__init__(
            parent,
            title=title,
            size=(780, 680),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self._ctrl = controller
        self._existing = existing
        self._closed = False
        self._saved_pack: LanguagePack | None = None
        self._synths = available_synths()
        self._synth_ids = [""] + [s.identifier for s in self._synths]
        self._synth_labels = ["（回退使用普通话默认提词语音）"] + [f"{s.label} ({s.identifier})" for s in self._synths]
        self._voice_ids: list[str] = [""]
        self._voices_loaded_for = ""
        self._pending_voice = ""
        self._driver_profiles: dict[str, dict] = settings.get_voice_driver_profiles()
        self._current_driver = ""
        self._updating_voice_controls = False
        self._homophones_src = ""
        self._phonetic_src = ""
        self._template_homophones_text: str | None = None

        root = wx.BoxSizer(wx.VERTICAL)
        scroll = wx.ScrolledWindow(self, style=wx.VSCROLL)
        scroll.SetScrollRate(0, 16)
        helper = guiHelper.BoxSizerHelper(scroll, orientation=wx.VERTICAL)

        if existing is None:
            self._tpl_keys = ["blank"] + list(LANGUAGE_TEMPLATES.keys())
            tpl_labels = ["（空白自定义语言）"] + [
                f"{LANGUAGE_TEMPLATES[k]['displayName']}（{k} — 含默认同音配套表）" for k in LANGUAGE_TEMPLATES
            ]
            self.tpl_choice = helper.addLabeledControl("快速套用预设模板(&T)：", wx.Choice, choices=tpl_labels)
            self.tpl_choice.SetSelection(0)
            _set_name(self.tpl_choice, "快速套用预设模板")
            self.tpl_choice.Bind(wx.EVT_CHOICE, self._on_template_selected)

        self.code_ctrl = helper.addLabeledControl(
            "语言代码（2~24 位英文小写，如 ja / ko / en / sichuan）(&I)：",
            wx.TextCtrl,
            value=existing.code if existing else "",
        )
        _set_name(self.code_ctrl, "语言代码")
        if existing is not None:
            self.code_ctrl.Enable(False)

        self.name_ctrl = helper.addLabeledControl(
            "语言显示名称（如 日语 / 四川话）(&N)：",
            wx.TextCtrl,
            value=existing.display_name if existing else "",
        )
        _set_name(self.name_ctrl, "语言显示名称")

        self._script_keys = [k for k, _ in _SCRIPT_CHOICES]
        self.script_choice = helper.addLabeledControl(
            "文字脚本与匹配规则(&S)：",
            wx.Choice,
            choices=[lbl for _, lbl in _SCRIPT_CHOICES],
        )
        cur_script = existing.script if existing else "mixed"
        self.script_choice.SetSelection(self._script_keys.index(cur_script) if cur_script in self._script_keys else 4)
        _set_name(self.script_choice, "文字脚本与匹配规则")

        self.mix_en_cb = helper.addItem(wx.CheckBox(scroll, label="允许在该语言中混读/混唱英语（推荐开启）(&E)"))
        self.mix_en_cb.SetValue(bool(existing.allow_english_mixing) if existing else True)

        self.qwen_ctrl = helper.addLabeledControl(
            "Qwen3-ASR 识别语言名（留空自动，如 English / Japanese / Sichuan / Wu / Minnan）：",
            wx.TextCtrl,
            value=(existing.asr_qwen or "") if existing else "",
        )
        _set_name(self.qwen_ctrl, "Qwen3-ASR 识别语言名")

        self._sv_keys = [k for k, _ in _SENSEVOICE_CHOICES]
        self.sv_choice = helper.addLabeledControl(
            "SenseVoiceSmall 映射语言：",
            wx.Choice,
            choices=[lbl for _, lbl in _SENSEVOICE_CHOICES],
        )
        cur_sv = existing.asr_sensevoice if existing else "auto"
        self.sv_choice.SetSelection(self._sv_keys.index(cur_sv) if cur_sv in self._sv_keys else 0)
        _set_name(self.sv_choice, "SenseVoiceSmall 映射语言")

        self._fr_keys = [k for k, _ in _FIRERED_CHOICES]
        self.fr_choice = helper.addLabeledControl(
            "FireRedASR 兼容策略：",
            wx.Choice,
            choices=[lbl for _, lbl in _FIRERED_CHOICES],
        )
        cur_fr = existing.asr_firered if existing else "auto"
        self.fr_choice.SetSelection(self._fr_keys.index(cur_fr) if cur_fr in self._fr_keys else 0)
        _set_name(self.fr_choice, "FireRedASR 兼容策略")

        self._al_keys = [k for k, _ in _ALIGNER_CHOICES]
        self.al_choice = helper.addLabeledControl(
            "Qwen3-ForcedAligner 离线打轴映射：",
            wx.Choice,
            choices=[lbl for _, lbl in _ALIGNER_CHOICES],
        )
        cur_al = (existing.asr_aligner or "") if existing else ""
        self.al_choice.SetSelection(self._al_keys.index(cur_al) if cur_al in self._al_keys else 0)
        _set_name(self.al_choice, "Qwen3-ForcedAligner 离线打轴映射")

        self.aliases_ctrl = helper.addLabeledControl(
            "识别结果语种别名（逗号分隔，用于识别结果语种归一化）：",
            wx.TextCtrl,
            value=", ".join(existing.detected_aliases) if existing else "",
        )
        _set_name(self.aliases_ctrl, "识别结果语种别名")

        self.cmds_ctrl = helper.addLabeledControl(
            "免手切换语音指令（逗号分隔，例如 切换日语, 日语模式）：",
            wx.TextCtrl,
            value=", ".join(existing.switch_commands) if existing else "",
        )
        _set_name(self.cmds_ctrl, "免手切换语音指令")

        # 配套文件区：同音字词表 & 音素映射表
        files_box = wx.StaticBoxSizer(wx.VERTICAL, scroll, "配套语言文件（选填，用于提升该语言的唱歌/方言容错匹配）")
        files_helper = guiHelper.BoxSizerHelper(scroll, sizer=files_box)
        self.homo_ctrl = files_helper.addLabeledControl(
            "同音/近音字词表文件（.txt 或 .json，每行一组）：",
            wx.TextCtrl,
            value=existing.homophones_file if existing else "",
        )
        _set_name(self.homo_ctrl, "同音近音字词表文件")
        homo_btn = files_helper.addItem(wx.Button(files_box.GetStaticBox(), label="浏览并附加同音字词表文件…"))
        homo_btn.Bind(wx.EVT_BUTTON, self._on_browse_homophones)

        self.phon_ctrl = files_helper.addLabeledControl(
            "音素读音映射表文件（.tsv / .txt / .json，字词=读音）：",
            wx.TextCtrl,
            value=existing.phonetic_map_file if existing else "",
        )
        _set_name(self.phon_ctrl, "音素读音映射表文件")
        phon_btn = files_helper.addItem(wx.Button(files_box.GetStaticBox(), label="浏览并附加音素映射表文件…"))
        phon_btn.Bind(wx.EVT_BUTTON, self._on_browse_phonetic)
        helper.addItem(files_box, flag=wx.EXPAND)

        # 专属提词语音配置区
        voice_box = wx.StaticBoxSizer(wx.VERTICAL, scroll, "该语言的专属提词语音（留空则回退普通话提词语音）")
        v_helper = guiHelper.BoxSizerHelper(scroll, sizer=voice_box)
        cur_driver, cur_voice = split_voice(existing.voice_identifier if existing else "")
        self._pending_voice = cur_voice
        self._current_driver = cur_driver

        self.driver_choice = v_helper.addLabeledControl("提词语音接口：", wx.Choice, choices=self._synth_labels)
        self.driver_choice.SetSelection(self._synth_ids.index(cur_driver) if cur_driver in self._synth_ids else 0)
        _set_name(self.driver_choice, "提词语音接口")
        self.driver_choice.Bind(wx.EVT_CHOICE, self._on_driver_changed)

        self.voice_choice = v_helper.addLabeledControl("提词音色：", wx.Choice, choices=["（默认或回退）"])
        self.voice_choice.SetSelection(0)
        _set_name(self.voice_choice, "提词音色")

        self.rate_spin = v_helper.addLabeledControl(
            "语速：", nvdaControls.SelectOnFocusSpinCtrl, min=0, max=100,
            initial=int(existing.voice_rate if existing else 58),
        )
        _set_name(self.rate_spin, "语速")
        self.pitch_spin = v_helper.addLabeledControl(
            "语调：", nvdaControls.SelectOnFocusSpinCtrl, min=0, max=100,
            initial=int(existing.voice_pitch if existing else 50),
        )
        _set_name(self.pitch_spin, "语调")
        self.vol_spin = v_helper.addLabeledControl(
            "音量：", nvdaControls.SelectOnFocusSpinCtrl, min=0, max=100,
            initial=int(existing.voice_volume if existing else 100),
        )
        _set_name(self.vol_spin, "音量")
        self.sample_ctrl = v_helper.addLabeledControl(
            "试听文本：",
            wx.TextCtrl,
            value=(existing.sample_text if existing else ""),
        )
        _set_name(self.sample_ctrl, "试听文本")
        preview_btn = v_helper.addItem(wx.Button(voice_box.GetStaticBox(), label="试听该语言提词语音"))
        preview_btn.Bind(wx.EVT_BUTTON, self._on_preview)
        helper.addItem(voice_box, flag=wx.EXPAND)

        outer_scroll = wx.BoxSizer(wx.VERTICAL)
        outer_scroll.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 10)
        scroll.SetSizer(outer_scroll)
        root.Add(scroll, 1, wx.EXPAND | wx.ALL, 6)

        btns = wx.BoxSizer(wx.HORIZONTAL)
        btns.AddStretchSpacer()
        save_btn = wx.Button(self, wx.ID_ANY, label="保存语言包(&O)")
        save_btn.SetDefault()
        save_btn.Bind(wx.EVT_BUTTON, self._on_save)
        close_btn = wx.Button(self, wx.ID_ANY, label="取消(&C)")
        close_btn.Bind(wx.EVT_BUTTON, lambda _e: self.EndModal(0))
        btns.Add(save_btn, 0, wx.RIGHT, 8)
        btns.Add(close_btn, 0)
        root.Add(btns, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        self.SetSizer(root)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        self.CenterOnParent()
        wx.CallAfter(self._load_voices)

    @property
    def saved_pack(self) -> LanguagePack | None:
        return self._saved_pack

    def _on_char_hook(self, event) -> None:
        if event.GetKeyCode() == wx.WXK_ESCAPE:
            self.EndModal(0)
            return
        event.Skip()

    def _on_template_selected(self, _event) -> None:
        sel = self.tpl_choice.GetSelection()
        key = self._tpl_keys[sel] if 0 <= sel < len(self._tpl_keys) else "blank"
        if key == "blank" or key not in LANGUAGE_TEMPLATES:
            self._template_homophones_text = None
            return
        tpl = LANGUAGE_TEMPLATES[key]
        asr = tpl.get("asr") or {}
        self.code_ctrl.SetValue(tpl["code"])
        self.name_ctrl.SetValue(tpl["displayName"])
        sc = tpl.get("script", "mixed")
        self.script_choice.SetSelection(self._script_keys.index(sc) if sc in self._script_keys else 4)
        self.mix_en_cb.SetValue(bool(tpl.get("allowEnglishMixing", True)))
        self.qwen_ctrl.SetValue(str(asr.get("qwen") or ""))
        sv = asr.get("sensevoice", "auto")
        self.sv_choice.SetSelection(self._sv_keys.index(sv) if sv in self._sv_keys else 0)
        fr = asr.get("firered", "auto")
        self.fr_choice.SetSelection(self._fr_keys.index(fr) if fr in self._fr_keys else 0)
        al = asr.get("aligner") or ""
        self.al_choice.SetSelection(self._al_keys.index(al) if al in self._al_keys else 0)
        self.aliases_ctrl.SetValue(", ".join(asr.get("detectedAliases") or []))
        self.cmds_ctrl.SetValue(", ".join(tpl.get("switchCommands") or []))
        self.sample_ctrl.SetValue(str(tpl.get("sampleText") or ""))
        self._template_homophones_text = tpl.get("defaultHomophones")
        if self._template_homophones_text and not self._homophones_src:
            self.homo_ctrl.SetValue("homophones.txt（将随模板自动生成）")

    def _on_browse_homophones(self, _event) -> None:
        with wx.FileDialog(
            self, "选择同音/近音配套文件",
            wildcard="同音字词表 (*.txt;*.json)|*.txt;*.json|所有文件 (*.*)|*.*",
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self._homophones_src = dlg.GetPath()
                self._template_homophones_text = None
                self.homo_ctrl.SetValue(self._homophones_src)

    def _on_browse_phonetic(self, _event) -> None:
        with wx.FileDialog(
            self, "选择音素映射配套文件",
            wildcard="音素映射表 (*.tsv;*.txt;*.json;*.csv)|*.tsv;*.txt;*.json;*.csv|所有文件 (*.*)|*.*",
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                self._phonetic_src = dlg.GetPath()
                self.phon_ctrl.SetValue(self._phonetic_src)

    def _resolve_voice_id(self, driver: str) -> str:
        if not driver:
            return ""
        if self._voices_loaded_for == driver:
            sel_v = self.voice_choice.GetSelection()
            if 0 <= sel_v < len(self._voice_ids) and self._voice_ids[sel_v]:
                return str(self._voice_ids[sel_v])
        return str(self._pending_voice or "")

    def _snapshot_driver_profile(self, drv: str | None = None) -> None:
        if self._updating_voice_controls:
            return
        driver = self._current_driver if drv is None else drv
        if not driver:
            return
        vid = self._resolve_voice_id(driver)
        lang_code = self.code_ctrl.GetValue().strip().lower()
        settings.set_voice_driver_profile_in_map(
            self._driver_profiles,
            driver,
            voice=vid,
            rate=int(self.rate_spin.GetValue()),
            pitch=int(self.pitch_spin.GetValue()),
            volume=int(self.vol_spin.GetValue()),
            lang=lang_code,
        )

    def _on_driver_changed(self, _event) -> None:
        self._snapshot_driver_profile(self._current_driver)
        sel = self.driver_choice.GetSelection()
        new_driver = self._synth_ids[sel] if 0 <= sel < len(self._synth_ids) else ""
        self._current_driver = new_driver
        self._voices_loaded_for = ""
        self._voice_ids = [""]
        lang_code = self.code_ctrl.GetValue().strip().lower()
        saved = settings.get_voice_driver_profile(new_driver, lang=lang_code, profiles=self._driver_profiles)
        self._updating_voice_controls = True
        try:
            if saved:
                self._pending_voice = str(saved.get("voice") or "")
                self.rate_spin.SetValue(max(0, min(100, int(saved.get("rate", 58)))))
                self.pitch_spin.SetValue(max(0, min(100, int(saved.get("pitch", 50)))))
                self.vol_spin.SetValue(max(0, min(100, int(saved.get("volume", 100)))))
            else:
                self._pending_voice = ""
                self.rate_spin.SetValue(58)
                self.pitch_spin.SetValue(50)
                self.vol_spin.SetValue(100)
        finally:
            self._updating_voice_controls = False
        self._load_voices()

    def _load_voices(self) -> None:
        sel = self.driver_choice.GetSelection()
        driver = self._synth_ids[sel] if 0 <= sel < len(self._synth_ids) else ""
        self._voices_loaded_for = ""
        self._voice_ids = [""]
        if not driver:
            self.voice_choice.Set(["（回退使用普通话默认提词语音）"])
            self.voice_choice.SetSelection(0)
            return
        self.voice_choice.Set(["（正在读取音色列表…）"])
        self.voice_choice.SetSelection(0)

        def worker():
            try:
                voices = self._ctrl.voice.list_voices_for_driver(driver)
            except Exception:
                voices = []
            wx.CallAfter(self._apply_voices, driver, voices)

        threading.Thread(target=worker, daemon=True).start()

    def _apply_voices(self, driver: str, voices: list) -> None:
        if not self or self.IsBeingDeleted():
            return
        sel = self.driver_choice.GetSelection()
        cur_driver = self._synth_ids[sel] if 0 <= sel < len(self._synth_ids) else ""
        if cur_driver != driver:
            return
        self._updating_voice_controls = True
        try:
            if not voices:
                self.voice_choice.Set(["（默认音色）"])
                self.voice_choice.SetSelection(0)
                self._voice_ids = [""]
                self._voices_loaded_for = driver
                return
            self._voice_ids = [v.voice for v in voices]
            labels = [f"{v.label}" + (f" [{v.language}]" if v.language else "") for v in voices]
            self.voice_choice.Set(labels)
            idx = self._voice_ids.index(self._pending_voice) if self._pending_voice in self._voice_ids else 0
            self.voice_choice.SetSelection(idx)
            self._pending_voice = self._voice_ids[idx]
            self._voices_loaded_for = driver
        finally:
            self._updating_voice_controls = False

    def _selected_voice_ident(self) -> str:
        sel_d = self.driver_choice.GetSelection()
        driver = self._synth_ids[sel_d] if 0 <= sel_d < len(self._synth_ids) else ""
        if not driver:
            return ""
        vid = self._resolve_voice_id(driver)
        return f"{driver}|{vid}"

    def _on_preview(self, _event) -> None:
        sample = self.sample_ctrl.GetValue().strip() or f"{self.name_ctrl.GetValue().strip() or '新语言'} 语音试听。"
        self._ctrl.preview_voice(
            identifier=self._selected_voice_ident(),
            text=sample,
            rate=int(self.rate_spin.GetValue()),
            pitch=int(self.pitch_spin.GetValue()),
            volume=int(self.vol_spin.GetValue()),
            output_device="default",
            ear_channel="both",
        )

    def _on_save(self, _event) -> None:
        try:
            code = validate_language_code(self.code_ctrl.GetValue())
        except ValueError as exc:
            wx.MessageBox(str(exc), "语言代码无效", wx.OK | wx.ICON_WARNING, self)
            return
        display_name = self.name_ctrl.GetValue().strip()
        if not display_name:
            wx.MessageBox("请填写语言显示名称（例如 日语、英语、四川话）。", "缺少名称", wx.OK | wx.ICON_WARNING, self)
            return

        sc = self._script_keys[self.script_choice.GetSelection()]
        sv = self._sv_keys[self.sv_choice.GetSelection()]
        fr = self._fr_keys[self.fr_choice.GetSelection()]
        al = self._al_keys[self.al_choice.GetSelection()] or None
        qwen_name = self.qwen_ctrl.GetValue().strip() or None
        aliases = tuple(
            a.strip().lower() for a in self.aliases_ctrl.GetValue().replace("，", ",").split(",") if a.strip()
        ) or (code, display_name.lower())
        cmds = tuple(
            c.strip() for c in self.cmds_ctrl.GetValue().replace("，", ",").split(",") if c.strip()
        ) or (f"切换{display_name}", f"{display_name}模式")

        self._snapshot_driver_profile()
        settings.save_voice_driver_profiles(self._driver_profiles)
        thr = dict(self._existing.thresholds) if self._existing else {"similarity": 0.54, "advance": 0.61, "recover": 0.70}
        pack = LanguagePack(
            code=code,
            display_name=display_name,
            builtin=False,
            script=sc,
            allow_english_mixing=bool(self.mix_en_cb.GetValue()),
            fold_katakana=(sc == "kana"),
            asr_qwen=qwen_name,
            asr_sensevoice=sv,
            asr_firered=fr,
            asr_aligner=al,
            detected_aliases=aliases,
            thresholds=thr,
            switch_commands=cmds,
            homophones_file=(self._existing.homophones_file if self._existing else ""),
            phonetic_map_file=(self._existing.phonetic_map_file if self._existing else ""),
            voice_identifier=self._selected_voice_ident(),
            voice_rate=int(self.rate_spin.GetValue()),
            voice_pitch=int(self.pitch_spin.GetValue()),
            voice_volume=int(self.vol_spin.GetValue()),
            sample_text=self.sample_ctrl.GetValue().strip() or f"{display_name} voice preview.",
        )
        try:
            self._saved_pack = self._ctrl.language_packs.save_pack(
                pack,
                homophones_source=(self._homophones_src or None),
                homophones_text=(self._template_homophones_text if not self._homophones_src else None),
                phonetic_source=(self._phonetic_src or None),
            )
            self._ctrl.reload_language_packs()
        except Exception as exc:
            wx.MessageBox(f"保存语言包失败：{exc}", "保存失败", wx.OK | wx.ICON_ERROR, self)
            return
        self.EndModal(wx.ID_OK)


class LanguagePacksDialog(wx.Dialog):
    """非模态扩展语言与配套文件管理器（默认仅含内置普通话/粤语，支持用户自主扩充）。"""

    def __init__(self, parent, controller, on_changed=None):
        super().__init__(
            parent,
            title="Voice Prompter — 扩展语言与配套文件管理",
            size=(860, 620),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self._ctrl = controller
        self._on_changed = on_changed
        self._closed = False
        self._packs: list[LanguagePack] = []

        root = wx.BoxSizer(wx.VERTICAL)
        intro = wx.StaticText(
            self,
            label=(
                "默认内置普通话与粤语（均原生允许混读/混唱英语）。"
                "你可以在此自由新增任意语言（如英语、日语、韩语、各地方言），并为其附加同音字词表、音素映射表与专属提词语音。"
            ),
        )
        root.Add(intro, 0, wx.EXPAND | wx.ALL, 10)

        lbl_list = wx.StaticText(self, label="已安装的语言列表（内置与自定义扩展）(&L)：")
        root.Add(lbl_list, 0, wx.LEFT | wx.RIGHT, 10)
        self.pack_list = wx.ListBox(self, size=(-1, 170))
        self.pack_list.SetName("已安装的语言列表")
        self.pack_list.Bind(wx.EVT_LISTBOX, lambda _e: self._refresh_detail())
        root.Add(self.pack_list, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        self.add_btn = wx.Button(self, label="新增语言(&A)…")
        self.edit_btn = wx.Button(self, label="编辑所选语言(&E)…")
        self.import_btn = wx.Button(self, label="导入语言包(.zip)(&I)…")
        self.export_btn = wx.Button(self, label="导出语言包(&X)…")
        self.open_dir_btn = wx.Button(self, label="打开配套文件夹(&F)")
        self.del_btn = wx.Button(self, label="删除扩展语言(&D)")
        for btn, handler in (
            (self.add_btn, self._on_add),
            (self.edit_btn, self._on_edit),
            (self.import_btn, self._on_import),
            (self.export_btn, self._on_export),
            (self.open_dir_btn, self._on_open_dir),
            (self.del_btn, self._on_delete),
        ):
            btn.Bind(wx.EVT_BUTTON, handler)
            btn_row.Add(btn, 0, wx.RIGHT, 6)
        root.Add(btn_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        lbl_detail = wx.StaticText(self, label="所选语言的识别映射、配套文件与语音详情(&R)：")
        root.Add(lbl_detail, 0, wx.LEFT | wx.RIGHT, 10)
        self.detail_ctrl = wx.TextCtrl(
            self,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP | wx.HSCROLL,
            size=(-1, 200),
        )
        self.detail_ctrl.SetName("所选语言的识别映射、配套文件与语音详情")
        root.Add(self.detail_ctrl, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        bottom = wx.BoxSizer(wx.HORIZONTAL)
        bottom.AddStretchSpacer()
        close_btn = wx.Button(self, wx.ID_ANY, label="关闭(&C)")
        close_btn.Bind(wx.EVT_BUTTON, lambda _e: self.Close())
        bottom.Add(close_btn, 0)
        root.Add(bottom, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        self.SetSizer(root)
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        self.CenterOnScreen()
        self._refresh_list()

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
            self._ctrl.on_language_packs_closed(self)
        except Exception:
            pass
        self.Destroy()

    def _notify_changed(self) -> None:
        if callable(self._on_changed):
            try:
                self._on_changed()
            except Exception:
                pass

    def _refresh_list(self, select_code: str = "") -> None:
        self._packs = self._ctrl.language_packs.all_packs()
        labels = []
        for p in self._packs:
            tag = "[内置默认]" if p.builtin else "[用户扩展]"
            mix = "允许混英语" if p.allow_english_mixing else "仅本语"
            extra = []
            if p.homophones_file:
                extra.append(f"同音表({len(p.equiv_groups)}组)")
            if p.phonetic_map_file:
                extra.append(f"音素表({len(p.phonetic_map)}条)")
            extra_str = ("；配套：" + "、".join(extra)) if extra else ""
            labels.append(f"{tag} {p.display_name}（{p.code}，{mix}{extra_str}）")
        self.pack_list.Set(labels)
        idx = 0
        if select_code:
            idx = next((i for i, p in enumerate(self._packs) if p.code == select_code), 0)
        if labels:
            self.pack_list.SetSelection(idx)
        self._refresh_detail()

    def _selected_pack(self) -> LanguagePack | None:
        sel = self.pack_list.GetSelection()
        if 0 <= sel < len(self._packs):
            return self._packs[sel]
        return None

    def _refresh_detail(self) -> None:
        p = self._selected_pack()
        is_custom = bool(p and not p.builtin)
        self.edit_btn.Enable(is_custom)
        self.export_btn.Enable(is_custom)
        self.del_btn.Enable(is_custom)
        if not p:
            self.detail_ctrl.SetValue("暂无语言配置。")
            return
        lines = [
            f"语言名称：{p.display_name}（代码：{p.code}，{'内置默认' if p.builtin else '用户自定义扩展'}）",
            f"文字脚本：{p.script}；混读/混唱英语：{'默认允许' if p.allow_english_mixing else '关闭'}；片假名折叠：{'开启' if p.fold_katakana else '关闭'}",
            f"ASR 引擎映射：Qwen3-ASR={p.asr_qwen or '自动'}；SenseVoice={p.asr_sensevoice}；FireRedASR={p.asr_firered}；离线打轴(Aligner)={p.asr_aligner or '不支持'}",
            f"免手语音切换指令：{'、'.join(p.switch_commands) or '无'}",
            f"配套同音字词表：{p.homophones_file or '（内置或未附加）'}（共 {len(p.equiv_groups)} 组等价关系）",
            f"配套音素映射表：{p.phonetic_map_file or '（内置或未附加）'}（共 {len(p.phonetic_map)} 条读音映射）",
            f"专属提词语音：{p.voice_identifier or '（内置设置或回退普通话语音）'}（语速 {p.voice_rate}，语调 {p.voice_pitch}，音量 {p.voice_volume}）",
            f"语言包目录：{p.directory or str(self._ctrl.language_packs.directory)}",
        ]
        self.detail_ctrl.SetValue("\n".join(lines))

    def _on_add(self, _event) -> None:
        with LanguagePackEditorDialog(self, self._ctrl, existing=None) as dlg:
            if dlg.ShowModal() == wx.ID_OK and dlg.saved_pack:
                self._refresh_list(select_code=dlg.saved_pack.code)
                self._notify_changed()
                self._ctrl.announce(f"已添加扩展语言：{dlg.saved_pack.display_name}")

    def _on_edit(self, _event) -> None:
        p = self._selected_pack()
        if not p or p.builtin:
            return
        with LanguagePackEditorDialog(self, self._ctrl, existing=p) as dlg:
            if dlg.ShowModal() == wx.ID_OK and dlg.saved_pack:
                self._refresh_list(select_code=dlg.saved_pack.code)
                self._notify_changed()
                self._ctrl.announce(f"已更新扩展语言：{dlg.saved_pack.display_name}")

    def _on_import(self, _event) -> None:
        with wx.FileDialog(self, "选择语言包压缩包", wildcard="语言包压缩包 (*.zip)|*.zip") as dlg:
            if dlg.ShowModal() != wx.ID_OK:
                return
            try:
                pack = self._ctrl.language_packs.import_pack(dlg.GetPath())
                self._ctrl.reload_language_packs()
                self._refresh_list(select_code=pack.code)
                self._notify_changed()
                self._ctrl.announce(f"已成功导入扩展语言包：{pack.display_name}")
            except Exception as exc:
                wx.MessageBox(f"导入语言包失败：{exc}", "导入失败", wx.OK | wx.ICON_ERROR, self)

    def _on_export(self, _event) -> None:
        p = self._selected_pack()
        if not p or p.builtin:
            return
        with wx.FileDialog(
            self, f"导出语言包 — {p.display_name}",
            defaultFile=f"voiceprompter-lang-{p.code}.zip",
            wildcard="语言包压缩包 (*.zip)|*.zip",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        ) as dlg:
            if dlg.ShowModal() != wx.ID_OK:
                return
            try:
                out = self._ctrl.language_packs.export_pack(p.code, dlg.GetPath())
                self._ctrl.announce(f"已导出语言包到 {out.name}")
            except Exception as exc:
                wx.MessageBox(f"导出失败：{exc}", "导出失败", wx.OK | wx.ICON_ERROR, self)

    def _on_open_dir(self, _event) -> None:
        p = self._selected_pack()
        target = p.directory if (p and p.directory) else str(self._ctrl.language_packs.directory)
        os.makedirs(target, exist_ok=True)
        try:
            os.startfile(target)
        except Exception as exc:
            wx.MessageBox(f"无法打开文件夹：{exc}", "打开失败", wx.OK | wx.ICON_ERROR, self)

    def _on_delete(self, _event) -> None:
        p = self._selected_pack()
        if not p or p.builtin:
            return
        ans = wx.MessageBox(
            f"确定要删除扩展语言“{p.display_name}（{p.code}）”及其目录中的配套文件吗？",
            "确认删除扩展语言",
            wx.YES_NO | wx.NO_DEFAULT | wx.ICON_WARNING,
            self,
        )
        if ans != wx.YES:
            return
        self._ctrl.language_packs.delete_pack(p.code)
        self._ctrl.reload_language_packs()
        self._refresh_list()
        self._notify_changed()
        self._ctrl.announce(f"已删除扩展语言：{p.display_name}")
