"""搜歌与本地歌词库窗口（原生 Alt 播放菜单 + 保留全部播放快捷键 + 精简主界面）。"""
from __future__ import annotations

import wx
from gui import guiHelper

from .. import settings
from ..services.lyrics_cache import SongCandidate


_PLATFORM_CHOICES: tuple[tuple[str, str], ...] = (
    ("", "默认（全部平台）"),
    ("qqmusic", "QQ 音乐"),
    ("netease", "网易云音乐"),
    ("kugou", "酷狗音乐"),
    ("kuwo", "酷我音乐"),
    ("migu", "咪咕音乐"),
)


class SongSearchDialog(wx.Frame):
    def __init__(self, parent, controller):
        super().__init__(
            parent,
            title="Voice Prompter — 搜歌与本地曲库",
            size=(760, 520),
            style=wx.DEFAULT_FRAME_STYLE,
        )
        self._ctrl = controller
        self._closed = False
        self._candidates: list[SongCandidate] = []

        self._build_menu_bar()

        panel = wx.Panel(self)
        self._panel = panel
        helper = guiHelper.BoxSizerHelper(panel, orientation=wx.VERTICAL)

        self.query_input = helper.addLabeledControl(
            "歌名、歌手、专辑或歌词(&Q)：", wx.TextCtrl, style=wx.TE_PROCESS_ENTER, size=(500, -1),
        )
        self.query_input.SetName("歌名、歌手、专辑或歌词")
        self.query_input.Bind(wx.EVT_TEXT_ENTER, self._on_search)

        self._platform_keys = [k for k, _ in _PLATFORM_CHOICES]
        self.platform_choice = helper.addLabeledControl(
            "搜索平台(&E)：", wx.Choice, choices=[lbl for _, lbl in _PLATFORM_CHOICES],
        )
        self.platform_choice.SetSelection(0)
        self.platform_choice.SetName("搜索平台")

        search_row = wx.BoxSizer(wx.HORIZONTAL)
        self.search_btn = wx.Button(panel, label="联网搜索(&S)")
        self.search_btn.Bind(wx.EVT_BUTTON, self._on_search)
        search_row.Add(self.search_btn, 0, wx.RIGHT, 8)

        self.local_btn = wx.Button(panel, label="本地离线搜索(&B)")
        self.local_btn.Bind(wx.EVT_BUTTON, self._on_search_offline)
        search_row.Add(self.local_btn, 0, wx.RIGHT, 8)

        self.sing_btn = wx.Button(panel, label="唱一句找歌(&F)")
        self.sing_btn.Bind(wx.EVT_BUTTON, self._on_sing_search)
        search_row.Add(self.sing_btn, 0, wx.RIGHT, 12)

        self.acc_only_cb = wx.CheckBox(panel, label="优先伴奏版本(&I)")
        self.acc_only_cb.SetName("优先伴奏版本")
        search_row.Add(self.acc_only_cb, 0, wx.ALIGN_CENTER_VERTICAL)
        helper.addItem(search_row)

        self.status_label = helper.addItem(
            wx.StaticText(
                panel,
                label="输入关键词按回车搜索；按 Alt 打开“播放”菜单（或直接按 Alt+P 播放、Alt+K 暂停/继续、Alt+T 停止）。",
            )
        )

        # 列表与详情框采用“标签在上 + 全宽 wx.EXPAND + 不短换行”布局，确保读屏清晰完整
        list_box = wx.BoxSizer(wx.VERTICAL)
        list_box.Add(wx.StaticText(panel, label="搜索结果(&R)："), 0, wx.BOTTOM, 4)
        self.result_list = wx.ListBox(panel, style=wx.LB_SINGLE, size=(-1, 200))
        self.result_list.SetName("搜索结果")
        self.result_list.Bind(wx.EVT_LISTBOX, self._on_select)
        self.result_list.Bind(wx.EVT_LISTBOX_DCLICK, self._on_start_selected)
        self.result_list.Bind(wx.EVT_KEY_DOWN, self._on_result_key)
        list_box.Add(self.result_list, 1, wx.EXPAND | wx.BOTTOM, 8)

        list_box.Add(wx.StaticText(panel, label="歌曲详情(&V)："), 0, wx.BOTTOM, 4)
        self.preview_box = wx.TextCtrl(
            panel,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP | wx.HSCROLL,
            size=(-1, 115),
        )
        self.preview_box.SetName("歌曲详情")
        list_box.Add(self.preview_box, 0, wx.EXPAND)
        helper.addItem(list_box, proportion=1, flag=wx.EXPAND)

        mode_row = wx.BoxSizer(wx.HORIZONTAL)
        mode_row.Add(wx.StaticText(panel, label="工作模式："), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        self.mode_acc_radio = wx.RadioButton(panel, label="伴奏跟随(&A)", style=wx.RB_GROUP)
        self.mode_acc_radio.SetName("工作模式：伴奏跟随")
        self.mode_live_radio = wx.RadioButton(panel, label="弹唱模式(&L)")
        self.mode_live_radio.SetName("工作模式：弹唱模式")
        self.mode_acc_radio.Bind(wx.EVT_RADIOBUTTON, self._on_mode_radio_changed)
        self.mode_live_radio.Bind(wx.EVT_RADIOBUTTON, self._on_mode_radio_changed)
        mode_row.Add(self.mode_acc_radio, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
        mode_row.Add(self.mode_live_radio, 0, wx.ALIGN_CENTER_VERTICAL)
        helper.addItem(mode_row)
        self.sync_mode(str(settings.get("mode") or "singing_accompaniment"))

        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        self.start_btn = wx.Button(panel, label="启动提词(&G)")
        self.start_btn.Bind(wx.EVT_BUTTON, self._on_start_selected)
        btn_row.Add(self.start_btn, 0, wx.RIGHT, 8)

        btn_row.AddStretchSpacer()
        close_btn = wx.Button(panel, wx.ID_ANY, label="关闭(&C)")
        close_btn.Bind(wx.EVT_BUTTON, lambda _e: self.Close())
        btn_row.Add(close_btn, 0)
        helper.addItem(btn_row, flag=wx.EXPAND)

        panel_outer = wx.BoxSizer(wx.VERTICAL)
        panel_outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        panel.SetSizer(panel_outer)

        frame_outer = wx.BoxSizer(wx.VERTICAL)
        frame_outer.Add(panel, 1, wx.EXPAND)
        self.SetSizer(frame_outer)

        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        self._load_local_list(focus_list=False)
        self.query_input.SetFocus()
        self.CenterOnScreen()

    def _build_menu_bar(self) -> None:
        """将播放器全部功能放入原生 Alt 菜单栏，并完整保留所有 Alt+字母 快捷键。"""
        menubar = wx.MenuBar()
        play_menu = wx.Menu()

        self._id_play = wx.NewIdRef()
        self._id_toggle = wx.NewIdRef()
        self._id_stop = wx.NewIdRef()
        self._id_prev = wx.NewIdRef()
        self._id_next = wx.NewIdRef()
        self._id_rewind = wx.NewIdRef()
        self._id_forward = wx.NewIdRef()

        self.play_menu_item = play_menu.Append(self._id_play, "播放选中歌曲(&P)\tAlt+P")
        self.toggle_menu_item = play_menu.Append(self._id_toggle, "暂停 / 继续播放(&K)\tAlt+K")
        self.stop_menu_item = play_menu.Append(self._id_stop, "停止播放(&T)\tAlt+T")
        play_menu.AppendSeparator()
        self.prev_menu_item = play_menu.Append(self._id_prev, "上一首(&Z)\tAlt+Z")
        self.next_menu_item = play_menu.Append(self._id_next, "下一首(&N)\tAlt+N")
        play_menu.AppendSeparator()
        self.rewind_menu_item = play_menu.Append(self._id_rewind, "快退 10 秒(&J)\tAlt+J")
        self.forward_menu_item = play_menu.Append(self._id_forward, "快进 10 秒(&U)\tAlt+U")

        menubar.Append(play_menu, "播放(&M)")
        self.SetMenuBar(menubar)
        self._play_menu = play_menu

        self.Bind(wx.EVT_MENU, self._on_play_selected, id=self._id_play)
        self.Bind(wx.EVT_MENU, self._on_toggle_play, id=self._id_toggle)
        self.Bind(wx.EVT_MENU, self._on_stop_play, id=self._id_stop)
        self.Bind(wx.EVT_MENU, self._on_prev_track, id=self._id_prev)
        self.Bind(wx.EVT_MENU, self._on_next_track, id=self._id_next)
        self.Bind(wx.EVT_MENU, self._on_rewind, id=self._id_rewind)
        self.Bind(wx.EVT_MENU, self._on_forward, id=self._id_forward)

        self.SetAcceleratorTable(
            wx.AcceleratorTable(
                [
                    (wx.ACCEL_ALT, ord("P"), self._id_play),
                    (wx.ACCEL_ALT, ord("K"), self._id_toggle),
                    (wx.ACCEL_ALT, ord("T"), self._id_stop),
                    (wx.ACCEL_ALT, ord("Z"), self._id_prev),
                    (wx.ACCEL_ALT, ord("N"), self._id_next),
                    (wx.ACCEL_ALT, ord("J"), self._id_rewind),
                    (wx.ACCEL_ALT, ord("U"), self._id_forward),
                ]
            )
        )

    def _on_char_hook(self, event) -> None:
        code = event.GetKeyCode()
        if code == wx.WXK_ESCAPE:
            self.Close()
            return
        event.Skip()

    def _on_result_key(self, event) -> None:
        if event.GetKeyCode() in (wx.WXK_RETURN, wx.WXK_NUMPAD_ENTER):
            self._on_start_selected(event)
            return
        event.Skip()

    def _on_close(self, _event) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._ctrl.on_song_dialog_closed(self)
        except Exception:
            pass
        self.Destroy()

    def _load_local_list(self, *, focus_list: bool = True) -> None:
        songs = self._ctrl.lyrics_library.list_songs()
        self.show_results(songs, f"本地曲库共 {len(songs)} 首歌曲。", focus_list=focus_list)

    def _on_search_offline(self, _event) -> None:
        query = self.query_input.GetValue().strip()
        if not query:
            songs = self._ctrl.lyrics_library.list_songs()
            self.show_results(songs, f"本地曲库共 {len(songs)} 首歌曲。")
            if not songs:
                wx.CallAfter(self._ctrl.announce, "本地曲库暂无歌曲")
            return
        self.status_label.SetLabel(f"正在本地曲库离线搜索「{query}」…")
        wx.CallAfter(self._ctrl.search_songs, query, True, None, False, True)

    def _selected_platform(self) -> str:
        sel = self.platform_choice.GetSelection()
        if 0 <= sel < len(self._platform_keys):
            return str(self._platform_keys[sel] or "")
        return ""

    def _selected_sources(self) -> list[str] | None:
        plat = self._selected_platform()
        return [plat] if plat else None

    def _on_search(self, _event) -> None:
        query = self.query_input.GetValue().strip()
        if not query:
            self._on_search_offline(_event)
            return
        sources = self._selected_sources()
        plat_label = self.platform_choice.GetStringSelection() if sources else ""
        self.status_label.SetLabel(
            f"正在通过 {plat_label} 检索「{query}」…" if plat_label else f"正在检索「{query}」…"
        )
        acc_only = bool(self.acc_only_cb.GetValue())
        wx.CallAfter(self._ctrl.search_songs, query, True, sources, acc_only, False)

    def set_singing_active(self, active: bool) -> None:
        if not self._closed:
            self.sing_btn.SetLabel("唱完了，立即搜歌(&F)" if active else "唱一句找歌(&F)")

    def _on_sing_search(self, _event) -> None:
        wx.CallAfter(self._ctrl.toggle_sing_search)

    def show_status(self, text: str) -> None:
        if not self._closed:
            self.status_label.SetLabel(text)

    def show_results(
        self,
        candidates: list[SongCandidate],
        summary: str = "",
        *,
        focus_list: bool = True,
    ) -> None:
        if self._closed:
            return
        self.set_singing_active(False)
        self._candidates = list(candidates)
        self.result_list.Clear()
        for idx, item in enumerate(self._candidates, 1):
            self.result_list.Append(f"{idx}. {item.display_name}")
        if summary:
            self.status_label.SetLabel(summary)
        has_items = bool(self._candidates)
        self.start_btn.Enable(has_items)
        try:
            self.play_menu_item.Enable(has_items)
        except Exception:
            pass
        if has_items:
            self.result_list.SetSelection(0)
            self._update_preview(0)
            if focus_list:
                self.result_list.SetFocus()
        else:
            self.preview_box.SetValue("")

    def _update_preview(self, idx: int) -> None:
        if 0 <= idx < len(self._candidates):
            item = self._candidates[idx]
            fmt_label = "LRC 时间轴" if item.has_lrc else "纯歌词"
            lines = [
                f"歌名：{item.title or '未命名歌曲'}",
                f"歌手：{item.artist or '未知'}",
                f"专辑：{item.album_text}",
                f"时长：{item.duration_text}",
                f"来源：{item.source_label}（{fmt_label}）",
            ]
            if item.preview:
                lines.append(f"歌词预览：{item.preview}")
            if item.path:
                lines.append(f"本地缓存：{item.path}")
            self.preview_box.SetValue("\n".join(lines))

    def _on_select(self, _event) -> None:
        sel = self.result_list.GetSelection()
        if sel != wx.NOT_FOUND:
            self._update_preview(sel)

    def _selected_candidate(self) -> SongCandidate | None:
        sel = self.result_list.GetSelection()
        if sel == wx.NOT_FOUND and self._candidates:
            sel = 0
            self.result_list.SetSelection(0)
            self._update_preview(0)
        if 0 <= sel < len(self._candidates):
            return self._candidates[sel]
        return None

    def sync_mode(self, mode: str) -> None:
        if self._closed:
            return
        if mode == "singing_live":
            self.mode_live_radio.SetValue(True)
        else:
            self.mode_acc_radio.SetValue(True)

    def _selected_mode(self) -> str:
        return "singing_live" if self.mode_live_radio.GetValue() else "singing_accompaniment"

    def _on_mode_radio_changed(self, _event) -> None:
        mode = self._selected_mode()
        label = "弹唱模式" if mode == "singing_live" else "伴奏跟随模式"
        self.status_label.SetLabel(f"当前工作模式已切换为：{label}。")
        wx.CallAfter(self._ctrl.set_working_mode, mode, announce=False)

    def _start_selected(self, mode: str | None = None) -> None:
        candidate = self._selected_candidate()
        if candidate is None:
            self.status_label.SetLabel("当前列表没有可启动的歌曲，请先搜索或选择一首歌曲。")
            wx.CallAfter(self._ctrl.announce, "当前列表没有可启动的歌曲，请先搜索或选择一首歌曲")
            return
        eff_mode = mode or self._selected_mode()
        mode_label = "伴奏跟随" if eff_mode == "singing_accompaniment" else "弹唱模式"
        self.status_label.SetLabel(f"正在载入 {candidate.short_name} 并启动{mode_label}…")
        pref_plat = self._selected_platform()
        wx.CallAfter(
            self._ctrl.load_song_candidate,
            candidate,
            target_mode=eff_mode,
            auto_start=True,
            preferred_platform=pref_plat,
        )

    def _on_start_selected(self, _event) -> None:
        self._start_selected(self._selected_mode())

    def _on_start_accompaniment(self, _event) -> None:
        self.sync_mode("singing_accompaniment")
        self._start_selected("singing_accompaniment")

    def _on_start_live(self, _event) -> None:
        self.sync_mode("singing_live")
        self._start_selected("singing_live")

    # 兼容旧调用名称
    _on_load_accompaniment = _on_start_accompaniment
    _on_load_live = _on_start_live

    def _on_play_selected(self, _event) -> None:
        candidate = self._selected_candidate()
        if candidate is None:
            self.status_label.SetLabel("当前列表没有可播放的歌曲，请先搜索或选择一首歌曲。")
            wx.CallAfter(self._ctrl.announce, "当前列表没有可播放的歌曲，请先搜索或选择一首歌曲")
            return
        self.status_label.SetLabel(f"正在解析并播放 {candidate.short_name}…")
        pref_plat = self._selected_platform()
        wx.CallAfter(self._ctrl.play_song_accompaniment, candidate, list(self._candidates), pref_plat)

    def _on_toggle_play(self, _event) -> None:
        wx.CallAfter(self._ctrl.toggle_accompaniment_playback)

    def _on_stop_play(self, _event) -> None:
        wx.CallAfter(self._ctrl.stop_accompaniment_playback)

    def _on_prev_track(self, _event) -> None:
        wx.CallAfter(self._ctrl.prev_accompaniment)

    def _on_next_track(self, _event) -> None:
        wx.CallAfter(self._ctrl.next_accompaniment)

    def _on_rewind(self, _event) -> None:
        wx.CallAfter(self._ctrl.seek_accompaniment_relative, -10.0)

    def _on_forward(self, _event) -> None:
        wx.CallAfter(self._ctrl.seek_accompaniment_relative, 10.0)
