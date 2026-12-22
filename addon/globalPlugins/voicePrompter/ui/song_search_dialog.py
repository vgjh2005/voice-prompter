"""搜歌与本地歌词库对话框（全部控件使用 NVDA guiHelper 显式关联无障碍名称）。"""
from __future__ import annotations

import wx
from gui import guiHelper

from ..services.lyrics_cache import SongCandidate


class SongSearchDialog(wx.Dialog):
    def __init__(self, parent, controller):
        super().__init__(
            parent,
            title="Voice Prompter — 搜歌与本地歌词库",
            size=(740, 520),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self._ctrl = controller
        self._closed = False
        self._candidates: list[SongCandidate] = []

        helper = guiHelper.BoxSizerHelper(self, orientation=wx.VERTICAL)
        self.query_input = helper.addLabeledControl(
            "歌名、歌手或任意一句歌词(&Q)：", wx.TextCtrl, style=wx.TE_PROCESS_ENTER, size=(480, -1),
        )
        self.query_input.SetName("歌名、歌手或任意一句歌词")
        self.query_input.Bind(wx.EVT_TEXT_ENTER, self._on_search)

        action_row = wx.BoxSizer(wx.HORIZONTAL)
        self.search_btn = wx.Button(self, label="搜索歌曲(&S)")
        self.search_btn.Bind(wx.EVT_BUTTON, self._on_search)
        action_row.Add(self.search_btn, 0, wx.RIGHT, 8)

        self.sing_btn = wx.Button(self, label="唱一句或哼唱自动找歌词(&F)")
        self.sing_btn.Bind(wx.EVT_BUTTON, self._on_sing_search)
        action_row.Add(self.sing_btn, 0, wx.RIGHT, 8)

        self.local_btn = wx.Button(self, label="显示本地已缓存曲库(&B)")
        self.local_btn.Bind(wx.EVT_BUTTON, self._on_show_local)
        action_row.Add(self.local_btn, 0, wx.RIGHT, 8)

        self.align_btn = wx.Button(self, label="离线给纯歌词打轴生成 LRC(&G)…")
        self.align_btn.Bind(wx.EVT_BUTTON, lambda _e: self._ctrl.open_align_dialog(parent=self))
        action_row.Add(self.align_btn, 0)
        helper.addItem(action_row)

        self.status_label = helper.addItem(
            wx.StaticText(self, label="输入歌名或歌词按回车搜索；点击“唱一句或哼唱自动找歌词”即可通过麦克风识歌。")
        )

        # 列表与预览框采用“标签在上 + 全宽 wx.EXPAND + 不短换行”布局，避免窄栏截断
        list_box = wx.BoxSizer(wx.VERTICAL)
        list_box.Add(wx.StaticText(self, label="搜索结果与本地歌曲列表(&R)："), 0, wx.BOTTOM, 4)
        self.result_list = wx.ListBox(self, style=wx.LB_SINGLE, size=(-1, 180))
        self.result_list.SetName("搜索结果与本地歌曲列表")
        self.result_list.Bind(wx.EVT_LISTBOX, self._on_select)
        self.result_list.Bind(wx.EVT_LISTBOX_DCLICK, self._on_load_accompaniment)
        list_box.Add(self.result_list, 1, wx.EXPAND | wx.BOTTOM, 8)

        list_box.Add(wx.StaticText(self, label="歌曲与命中歌词预览(&V)："), 0, wx.BOTTOM, 4)
        self.preview_box = wx.TextCtrl(
            self,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP | wx.HSCROLL,
            size=(-1, 100),
        )
        self.preview_box.SetName("歌曲与命中歌词预览")
        list_box.Add(self.preview_box, 0, wx.EXPAND)
        helper.addItem(list_box, proportion=1, flag=wx.EXPAND)

        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        self.load_acc_btn = wx.Button(self, label="载入为伴奏同步模式(&A)")
        self.load_acc_btn.Bind(wx.EVT_BUTTON, self._on_load_accompaniment)
        btn_row.Add(self.load_acc_btn, 0, wx.RIGHT, 8)

        self.load_live_btn = wx.Button(self, label="载入为弹唱与清唱模式(&L)")
        self.load_live_btn.Bind(wx.EVT_BUTTON, self._on_load_live)
        btn_row.Add(self.load_live_btn, 0, wx.RIGHT, 8)

        btn_row.AddStretchSpacer()
        close_btn = wx.Button(self, wx.ID_ANY, label="关闭(&C)")
        close_btn.Bind(wx.EVT_BUTTON, lambda _e: self.Close())
        btn_row.Add(close_btn, 0)
        helper.addItem(btn_row, flag=wx.EXPAND)

        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        self.SetSizer(outer)
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        self._load_local_list()
        self.CenterOnScreen()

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
            self._ctrl.on_song_dialog_closed(self)
        except Exception:
            pass
        self.Destroy()

    def _load_local_list(self) -> None:
        songs = self._ctrl.lyrics_library.list_songs()
        self.show_results(songs, f"本地曲库共 {len(songs)} 首歌曲。")

    def _on_show_local(self, _event) -> None:
        self._load_local_list()

    def _on_search(self, _event) -> None:
        query = self.query_input.GetValue().strip()
        if not query:
            songs = self._ctrl.lyrics_library.list_songs()
            self.show_results(songs, f"本地曲库共 {len(songs)} 首歌曲。")
            if not songs:
                self._ctrl.announce("输入框为空且本地曲库暂无歌曲，请先输入歌名或歌词，或点击唱一句找歌词")
            else:
                self._ctrl.announce(f"已列出本地曲库共 {len(songs)} 首歌曲")
            return
        self.status_label.SetLabel(f"正在检索「{query}」…")
        self._ctrl.search_songs(query, notify_dialog=True)

    def set_singing_active(self, active: bool) -> None:
        if not self._closed:
            self.sing_btn.SetLabel("唱完了，立即搜歌(&F)" if active else "唱一句或哼唱自动找歌词(&F)")

    def _on_sing_search(self, _event) -> None:
        self._ctrl.toggle_sing_search()

    def show_status(self, text: str) -> None:
        if not self._closed:
            self.status_label.SetLabel(text)

    def show_results(self, candidates: list[SongCandidate], summary: str = "") -> None:
        if self._closed:
            return
        self.set_singing_active(False)
        self._candidates = list(candidates)
        self.result_list.Clear()
        for idx, item in enumerate(self._candidates, 1):
            self.result_list.Append(f"{idx}. {item.display_name}")
        if summary:
            self.status_label.SetLabel(summary)
        if self._candidates:
            self.result_list.SetSelection(0)
            self._update_preview(0)
            self.load_acc_btn.Enable(True)
            self.load_live_btn.Enable(True)
            self.result_list.SetFocus()
        else:
            self.preview_box.SetValue("")
            self.load_acc_btn.Enable(False)
            self.load_live_btn.Enable(False)

    def _update_preview(self, idx: int) -> None:
        if 0 <= idx < len(self._candidates):
            item = self._candidates[idx]
            lines = [f"歌曲：{item.display_name}"]
            if item.preview:
                lines.append(f"命中片段：{item.preview}")
            if item.path:
                lines.append(f"本地缓存：{item.path}")
            self.preview_box.SetValue("\n".join(lines))

    def _on_select(self, _event) -> None:
        sel = self.result_list.GetSelection()
        if sel != wx.NOT_FOUND:
            self._update_preview(sel)

    def _load_selected(self, mode: str) -> None:
        sel = self.result_list.GetSelection()
        if sel == wx.NOT_FOUND or not (0 <= sel < len(self._candidates)):
            return
        candidate = self._candidates[sel]
        self.status_label.SetLabel(f"正在载入 {candidate.display_name}…")
        self._ctrl.load_song_candidate(candidate, target_mode=mode)

    def _on_load_accompaniment(self, _event) -> None:
        self._load_selected("singing_accompaniment")

    def _on_load_live(self, _event) -> None:
        self._load_selected("singing_live")
