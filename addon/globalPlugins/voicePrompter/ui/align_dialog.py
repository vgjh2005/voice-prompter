"""离线纯文本歌词一键自动打轴生成 LRC 对话框（基于 Qwen3-ForcedAligner-0.6B，100% NVDA 无障碍）。"""
from __future__ import annotations

from pathlib import Path
import wx
from gui import guiHelper

from ..core.document import load_text_file

_EXTRA_ALIGNER_LANGS = (
    ("English", "英语（English）"),
    ("Japanese", "日语（Japanese）"),
    ("Korean", "韩语（Korean）"),
    ("French", "法语（French）"),
    ("German", "德语（German）"),
    ("Spanish", "西班牙语（Spanish）"),
    ("Portuguese", "葡萄牙语（Portuguese）"),
    ("Italian", "意大利语（Italian）"),
    ("Russian", "俄语（Russian）"),
)


class AlignLyricsDialog(wx.Dialog):
    """非模态离线 LRC 自动打轴对话框：选择本地原唱/干声音频 + 纯文本歌词，一键生成精准 LRC 并入库。"""

    def __init__(self, parent, controller):
        super().__init__(
            parent,
            title="Voice Prompter — 离线为纯文本歌词生成 LRC 时间轴",
            size=(820, 680),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self._ctrl = controller
        self._closed = False
        self._running = False
        self._generated_outputs: dict[str, str] = {}
        self._saved_path = ""

        self._format_keys = ("enhanced_lrc", "lrc", "srt", "vtt")
        self._format_meta = {
            "enhanced_lrc": ("增强逐字 LRC（带精确句尾时间，提词器伴奏同步最推荐）", ".lrc", "增强 LRC 歌词 (*.lrc)|*.lrc"),
            "lrc": ("标准行级 LRC（通用音乐播放器兼容）", ".lrc", "标准 LRC 歌词 (*.lrc)|*.lrc"),
            "srt": ("SRT 字幕（.srt，视频剪辑/播客通用）", ".srt", "SubRip 字幕 (*.srt)|*.srt"),
            "vtt": ("WebVTT 字幕（.vtt，网页/有声书通用）", ".vtt", "WebVTT 字幕 (*.vtt)|*.vtt"),
        }

        root = wx.BoxSizer(wx.VERTICAL)
        helper = guiHelper.BoxSizerHelper(self, orientation=wx.VERTICAL)

        intro = wx.StaticText(
            self,
            label=(
                "使用本地 Qwen3-ForcedAligner-0.6B 模型，将本地歌曲音频（原唱/人声）与纯文本歌词精准对齐，"
                "自动生成带时间轴的 LRC 文件并保存到本地曲库（如尚未下载打轴模型，请先在“语音识别与模型管理”中勾选“LRC 自动打轴”部署）。"
            ),
        )
        helper.addItem(intro, flag=wx.EXPAND)

        # 音频文件选择
        audio_row = wx.BoxSizer(wx.HORIZONTAL)
        audio_lbl = wx.StaticText(self, label="本地歌曲音频文件（.wav / .mp3 / .flac / .m4a）(&A)：")
        self.audio_ctrl = wx.TextCtrl(self, value="", size=(420, -1))
        self.audio_ctrl.SetName("本地歌曲音频文件")
        audio_btn = wx.Button(self, label="浏览音频…")
        audio_btn.Bind(wx.EVT_BUTTON, self._on_browse_audio)
        audio_row.Add(audio_lbl, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        audio_row.Add(self.audio_ctrl, 1, wx.EXPAND | wx.RIGHT, 8)
        audio_row.Add(audio_btn, 0)
        helper.addItem(audio_row, flag=wx.EXPAND)

        # 歌名 / 歌手 / 对齐语言
        meta_row = wx.BoxSizer(wx.HORIZONTAL)
        doc = controller.document
        self.title_ctrl = wx.TextCtrl(self, value=(doc.title if doc else ""), size=(180, -1))
        self.title_ctrl.SetName("歌名")
        self.artist_ctrl = wx.TextCtrl(self, value=(doc.artist if doc else ""), size=(150, -1))
        self.artist_ctrl.SetName("歌手")
        self._lang_keys, lang_labels = self._build_language_options()
        self.lang_choice = wx.Choice(self, choices=lang_labels)
        cur_lang = controller.language.language
        self.lang_choice.SetSelection(self._lang_keys.index(cur_lang) if cur_lang in self._lang_keys else 0)
        self.lang_choice.SetName("对齐语言")
        meta_row.Add(wx.StaticText(self, label="歌名："), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        meta_row.Add(self.title_ctrl, 1, wx.RIGHT, 10)
        meta_row.Add(wx.StaticText(self, label="歌手："), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        meta_row.Add(self.artist_ctrl, 1, wx.RIGHT, 10)
        meta_row.Add(wx.StaticText(self, label="语言(&L)："), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        meta_row.Add(self.lang_choice, 1)
        helper.addItem(meta_row, flag=wx.EXPAND)

        # 纯文本歌词编辑/导入区
        lyrics_hdr = wx.BoxSizer(wx.HORIZONTAL)
        lyrics_hdr.Add(wx.StaticText(self, label="待打轴的纯文本歌词（每行一句，可直接粘贴或导入 TXT）(&T)："), 1, wx.ALIGN_CENTER_VERTICAL)
        import_txt_btn = wx.Button(self, label="从 TXT 导入歌词(&I)…")
        import_txt_btn.Bind(wx.EVT_BUTTON, self._on_import_lyrics)
        lyrics_hdr.Add(import_txt_btn, 0)
        helper.addItem(lyrics_hdr, flag=wx.EXPAND)

        initial_lyrics = ""
        if doc is not None:
            initial_lyrics = "\n".join(u.text for u in doc.utterances)
        self.lyrics_ctrl = wx.TextCtrl(
            self,
            value=initial_lyrics,
            style=wx.TE_MULTILINE | wx.TE_DONTWRAP | wx.HSCROLL,
            size=(-1, 175),
        )
        self.lyrics_ctrl.SetName("待打轴的纯文本歌词")
        helper.addItem(self.lyrics_ctrl, proportion=1, flag=wx.EXPAND)

        # 进度条与按钮区
        self.progress_label = wx.StaticText(self, label="当前状态：就绪（请选择音频与纯文本歌词后点击“开始离线生成 LRC 时间轴”）")
        helper.addItem(self.progress_label, flag=wx.EXPAND)
        self.progress_bar = wx.Gauge(self, range=100, style=wx.GA_HORIZONTAL | wx.GA_SMOOTH, size=(-1, 18))
        self.progress_bar.SetName("离线打轴进度")
        helper.addItem(self.progress_bar, flag=wx.EXPAND)

        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        self.start_btn = wx.Button(self, label="开始离线生成 LRC 时间轴(&G)")
        self.start_btn.SetDefault()
        self.start_btn.Bind(wx.EVT_BUTTON, self._on_start)
        self.cancel_btn = wx.Button(self, label="取消任务(&X)")
        self.cancel_btn.Enable(False)
        self.cancel_btn.Bind(wx.EVT_BUTTON, lambda _e: self._ctrl.cancel_align_lyrics())
        self.load_btn = wx.Button(self, label="直接载入到伴奏同步模式(&P)")
        self.load_btn.Enable(False)
        self.load_btn.Bind(wx.EVT_BUTTON, self._on_load_generated)
        self.save_as_btn = wx.Button(self, label="另存为所选格式文件(&S)…")
        self.save_as_btn.Enable(False)
        self.save_as_btn.Bind(wx.EVT_BUTTON, self._on_save_as)
        for b in (self.start_btn, self.cancel_btn, self.load_btn, self.save_as_btn):
            btn_row.Add(b, 0, wx.RIGHT, 8)
        btn_row.AddStretchSpacer()
        close_btn = wx.Button(self, wx.ID_ANY, label="关闭(&C)")
        close_btn.Bind(wx.EVT_BUTTON, lambda _e: self.Close())
        btn_row.Add(close_btn, 0)
        helper.addItem(btn_row, flag=wx.EXPAND)

        # 输出格式切换与预览框（单次对齐同时生成 4 种格式，秒切预览与导出）
        fmt_row = wx.BoxSizer(wx.HORIZONTAL)
        fmt_row.Add(wx.StaticText(self, label="预览与导出格式(&F)："), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        self.format_choice = wx.Choice(
            self,
            choices=[self._format_meta[k][0] for k in self._format_keys],
        )
        self.format_choice.SetSelection(0)
        self.format_choice.SetName("预览与导出格式")
        self.format_choice.Bind(wx.EVT_CHOICE, self._on_format_changed)
        fmt_row.Add(self.format_choice, 1, wx.EXPAND)
        helper.addItem(fmt_row, flag=wx.EXPAND)

        helper.addItem(wx.StaticText(self, label="生成的时间轴 / 字幕预览(&R)："))
        self.result_ctrl = wx.TextCtrl(
            self,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP | wx.HSCROLL,
            size=(-1, 150),
        )
        self.result_ctrl.SetName("生成的时间轴与字幕预览")
        helper.addItem(self.result_ctrl, proportion=1, flag=wx.EXPAND)

        root.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        self.SetSizer(root)
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        self.CenterOnScreen()

    def _build_language_options(self) -> tuple[list[str], list[str]]:
        keys: list[str] = ["zh", "yue"]
        labels: list[str] = ["普通话（Chinese）", "粤语（Cantonese）"]
        seen_aligner = {"Chinese", "Cantonese"}
        for pack in self._ctrl.language_packs.custom_packs():
            if pack.asr_aligner:
                keys.append(pack.code)
                labels.append(f"{pack.display_name}（扩展：{pack.asr_aligner}）")
                seen_aligner.add(pack.asr_aligner)
        for al_key, al_lbl in _EXTRA_ALIGNER_LANGS:
            if al_key not in seen_aligner:
                keys.append(al_key)
                labels.append(al_lbl)
        return keys, labels

    def _on_char_hook(self, event) -> None:
        if event.GetKeyCode() == wx.WXK_ESCAPE:
            self.Close()
            return
        event.Skip()

    def _on_close(self, _event) -> None:
        if self._closed:
            return
        self._closed = True
        if self._running:
            try:
                self._ctrl.cancel_align_lyrics()
            except Exception:
                pass
        try:
            self._ctrl.on_align_dialog_closed(self)
        except Exception:
            pass
        self.Destroy()

    def _on_browse_audio(self, _event) -> None:
        with wx.FileDialog(
            self, "选择歌曲音频文件",
            wildcard="音频文件 (*.wav;*.mp3;*.flac;*.m4a;*.ogg)|*.wav;*.mp3;*.flac;*.m4a;*.ogg|所有文件 (*.*)|*.*",
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                path = dlg.GetPath()
                self.audio_ctrl.SetValue(path)
                if not self.title_ctrl.GetValue().strip():
                    self.title_ctrl.SetValue(Path(path).stem)

    def _on_import_lyrics(self, _event) -> None:
        with wx.FileDialog(
            self, "选择纯文本歌词文件",
            wildcard="歌词与文本 (*.txt;*.lrc)|*.txt;*.lrc|所有文件 (*.*)|*.*",
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                try:
                    text = load_text_file(dlg.GetPath())
                    self.lyrics_ctrl.SetValue(text)
                    if not self.title_ctrl.GetValue().strip():
                        self.title_ctrl.SetValue(Path(dlg.GetPath()).stem)
                except Exception as exc:
                    wx.MessageBox(f"读取歌词失败：{exc}", "读取失败", wx.OK | wx.ICON_ERROR, self)

    def _set_busy(self, busy: bool) -> None:
        self._running = busy
        self.start_btn.Enable(not busy)
        self.cancel_btn.Enable(busy)

    def _on_start(self, _event) -> None:
        audio = self.audio_ctrl.GetValue().strip()
        lyrics = self.lyrics_ctrl.GetValue().strip()
        if not audio:
            self._ctrl.announce("请先选择本地歌曲音频文件")
            return
        if not lyrics:
            self._ctrl.announce("请先输入或导入纯文本歌词")
            return
        sel = self.lang_choice.GetSelection()
        lang = self._lang_keys[sel] if 0 <= sel < len(self._lang_keys) else "zh"
        title = self.title_ctrl.GetValue().strip() or Path(audio).stem
        artist = self.artist_ctrl.GetValue().strip()
        self._generated_outputs = {}
        self._saved_path = ""
        self.load_btn.Enable(False)
        self.save_as_btn.Enable(False)
        self._set_busy(True)
        self.progress_bar.SetValue(5)
        self.progress_label.SetLabel("当前状态：正在启动离线打轴任务…")
        self._ctrl.start_align_lyrics(audio, lyrics, language=lang, title=title, artist=artist)

    def _selected_format_key(self) -> str:
        sel = self.format_choice.GetSelection()
        return self._format_keys[sel] if 0 <= sel < len(self._format_keys) else "enhanced_lrc"

    def _refresh_preview(self) -> None:
        key = self._selected_format_key()
        self.result_ctrl.SetValue(self._generated_outputs.get(key, ""))

    def _on_format_changed(self, _event) -> None:
        if self._generated_outputs:
            self._refresh_preview()

    def show_progress(self, event: dict) -> None:
        if self._closed:
            return
        pct = int(event.get("percent") or 0)
        msg = str(event.get("message") or "")
        self.progress_bar.SetValue(max(0, min(100, pct)))
        if msg:
            self.progress_label.SetLabel(f"当前状态：{msg}")

    def show_complete(self, event: dict, saved_path: str = "") -> None:
        if self._closed:
            return
        self._set_busy(False)
        ok = bool(event.get("ok"))
        msg = str(event.get("message") or "")
        self.progress_bar.SetValue(100 if ok else 0)
        self.progress_label.SetLabel(f"当前状态：{msg}")
        if ok:
            lrc_std = str(event.get("lrcText") or "")
            lrc_enh = str(event.get("enhancedLrcText") or lrc_std)
            self._generated_outputs = {
                "enhanced_lrc": lrc_enh,
                "lrc": lrc_std,
                "srt": str(event.get("srtText") or ""),
                "vtt": str(event.get("vttText") or ""),
            }
            self._saved_path = saved_path
            self._refresh_preview()
            has_any = bool(lrc_enh or lrc_std)
            self.load_btn.Enable(has_any)
            self.save_as_btn.Enable(has_any)

    def _on_load_generated(self, _event) -> None:
        content = self._generated_outputs.get("enhanced_lrc") or self._generated_outputs.get("lrc") or ""
        if not content:
            return
        title = self.title_ctrl.GetValue().strip() or Path(self.audio_ctrl.GetValue().strip() or "未命名").stem
        artist = self.artist_ctrl.GetValue().strip()
        self._ctrl.load_text(
            content,
            source_path=self._saved_path,
            title=title,
            artist=artist,
            target_mode="singing_accompaniment",
        )

    def _on_save_as(self, _event) -> None:
        key = self._selected_format_key()
        content = self._generated_outputs.get(key) or ""
        if not content:
            return
        _label, ext, wildcard = self._format_meta[key]
        default_name = (self.title_ctrl.GetValue().strip() or "lyrics") + ext
        with wx.FileDialog(
            self, f"保存生成的 {ext.upper().lstrip('.')} 文件",
            defaultFile=default_name,
            wildcard=wildcard,
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        ) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                try:
                    Path(dlg.GetPath()).write_text(content, encoding="utf-8")
                    if ext == ".lrc":
                        self._saved_path = dlg.GetPath()
                    self._ctrl.announce(f"已保存文件：{Path(dlg.GetPath()).name}")
                except Exception as exc:
                    wx.MessageBox(f"保存失败：{exc}", "保存失败", wx.OK | wx.ICON_ERROR, self)
