"""NVDA 系统托盘菜单视图适配器：单一真相源订阅 + 菜单打开强制同步。

严格遵守 NVDA 退出安全边界：detach() 只解绑事件并清空引用，绝不对菜单调用 Remove/Destroy，
避免 NVDA 退出/重启时触发 0xc0000374 堆损坏。
"""
from __future__ import annotations

import wx
import gui
import speech
from logHandler import log

from ..config import MICROPHONE_LABELS, MODE_LABELS
from ..core.state import AppState


def compute_menu_view(state: AppState) -> dict:
    """纯函数：把 AppState 映射为所有菜单项的精确标题与启用状态（便于单元测试）。"""
    clip_note = "；剪贴板监视已开启" if state.clipboard_monitor else ""
    mode_label = MODE_LABELS.get(state.mode, state.mode)
    mic_label = MICROPHONE_LABELS.get(state.microphone_status, state.microphone_status)
    if state.has_document:
        pos = f"第 {state.sentence_index + 1} 句，共 {state.sentence_count} 句"
        if state.document_title:
            pos = f"《{state.document_title}》{pos}"
        if state.document_timed:
            pos += "（LRC）"
    else:
        pos = "未载入文稿"

    run = state.run_state
    if run == "loading":
        short = "正在加载模型"
        status = f"状态：正在加载识别模型（{mode_label}）。{pos}；{mic_label}{clip_note}。"
    elif run == "song_search":
        short = "正在听唱搜歌"
        status = f"状态：正在听唱搜歌，请清唱或念出 1～2 句歌词；{mic_label}{clip_note}。"
    elif run == "following":
        if state.is_capturing:
            short = f"正在跟随 {state.sentence_index + 1}/{state.sentence_count}" if state.has_document else "正在跟随"
            sync_note = f"；已同步伴奏 {state.media_position:.0f}s" if state.media_synced else ""
            status = f"状态：正在跟随（{mode_label}）。{pos}；麦克风正在采集{sync_note}{clip_note}。"
        else:
            short = "正在加载模型"
            status = f"状态：正在准备跟随（{mode_label}）。{pos}；{mic_label}{clip_note}。"
    elif run == "paused":
        short = f"已暂停 {state.sentence_index + 1}/{state.sentence_count}" if state.has_document else "已暂停"
        status = f"状态：已暂停（{mode_label}）。{pos}；不自动推进，麦克风仍监听语音指令{clip_note}。"
    elif run == "waiting":
        short = "等待开始跟随" if state.has_document else "等待语音指令"
        status = f"状态：{short}（{mode_label}）。{pos}；{mic_label}{clip_note}。"
    else:
        short = "已停止"
        status = f"状态：已停止（麦克风已释放，{mode_label}）；{pos}{clip_note}。"

    if run == "stopped":
        follow_label = "开始跟随(&S)" if state.has_document else "开始跟随或进入语音指令(&S)"
    elif run == "waiting" and state.has_document:
        follow_label = "开始跟随(&S)"
    elif run == "waiting":
        follow_label = "停止等待语音指令(&S)"
    elif run == "song_search":
        follow_label = "取消听唱搜歌(&S)"
    else:
        follow_label = "停止跟随并释放麦克风(&S)"

    return {
        "submenu_label": f"Voice Prompter — {short}(&V)",
        "status_label": status,
        "follow_label": follow_label,
        "follow_enabled": True,
        "pause_label": "恢复跟随(&P)" if run == "paused" else "暂停跟随(&P)",
        "pause_enabled": state.can_pause,
        "search_enabled": state.can_search_song,
        "sing_search_label": "取消听唱找歌词(&F)" if run == "song_search" else "唱一句自动找歌词(&F)",
        "sing_search_enabled": state.can_search_song,
        "capture_enabled": state.can_capture_clipboard,
        "restore_enabled": state.can_restore_session,
        "center_enabled": state.can_open_recognition_center,
    }


class PrompterMenuView:
    """将 AppStateStore 单向投影到 NVDA 选项菜单的 Voice Prompter 子菜单。"""

    def __init__(self, controller):
        self._controller = controller
        self._parent = None
        self._menu = None
        self._submenu_item = None
        self._items: dict[str, wx.MenuItem] = {}
        self._cache: dict = {}
        self._unsubscribe = None
        self._attached = False

    def attach(self) -> None:
        preferences = gui.mainFrame.sysTrayIcon.preferencesMenu
        self._parent = preferences
        self._menu = wx.Menu()

        status_item = self._menu.Append(wx.ID_ANY, "状态：已停止（麦克风已释放）")
        status_item.Enable(False)
        self._items["status"] = status_item
        self._menu.AppendSeparator()

        def add_action(key: str, label: str, callback, speech_delay: bool = True):
            item = self._menu.Append(wx.ID_ANY, label)
            if speech_delay:
                handler = lambda _evt, cb=callback: self._schedule_action(cb)
            else:
                handler = lambda _evt, cb=callback: wx.CallAfter(cb)
            self._menu.Bind(wx.EVT_MENU, handler, item)
            self._items[key] = item
            return item

        add_action("follow", "开始跟随或进入语音指令(&S)", self._controller.toggle_follow)
        add_action("pause", "暂停跟随(&P)", self._controller.toggle_pause)
        self._menu.AppendSeparator()
        add_action("sing_search", "唱一句自动找歌词(&F)", self._controller.toggle_sing_search)
        add_action("search_dialog", "搜歌与本地歌词库(&Q)…", self._controller.open_song_search, speech_delay=False)
        add_action("lx_sources", "管理 LX Music 自定义音源(&M)…", self._controller.open_lx_source_dialog, speech_delay=False)
        add_action("align_lyrics", "离线为纯歌词生成 LRC 时间轴(&A)…", self._controller.open_align_dialog, speech_delay=False)
        add_action("open_file", "打开 TXT / LRC 文稿(&O)…", self._controller.open_document, speech_delay=False)
        add_action("capture", "捕获当前剪贴板文本(&I)", self._controller.capture_clipboard)
        add_action("restore", "恢复上次会话(&H)", self._controller.restore_session)
        self._menu.AppendSeparator()
        add_action("center", "语音识别与模型管理(&R)…", self._controller.open_recognition_center, speech_delay=False)
        add_action("settings", "Voice Prompter 设置(&G)…", self._controller.open_settings, speech_delay=False)
        add_action("manual", "打开用户手册(&L)", self._controller.open_user_manual)

        self._submenu_item = preferences.AppendSubMenu(
            self._menu, "Voice Prompter(&V)", "Voice Prompter 离线智能演讲与唱歌提词器",
        )
        gui.mainFrame.sysTrayIcon.Bind(wx.EVT_MENU_OPEN, self._on_menu_open)
        gui.mainFrame.Bind(wx.EVT_MENU_OPEN, self._on_menu_open)
        self._unsubscribe = self._controller.store.subscribe(self._on_state_changed)
        self._attached = True
        self.refresh(self._controller.store.state, force=True)

    def _schedule_action(self, callback) -> None:
        def run():
            if not self._attached or not self._controller.ready:
                return
            try:
                try:
                    speech.cancelSpeech()
                except Exception:
                    pass
                callback()
                self.refresh(self._controller.store.state, force=True)
            except Exception:
                log.error("Voice Prompter 2 菜单动作执行失败", exc_info=True)
        self._controller.call_later(120, run)

    def _on_menu_open(self, event) -> None:
        try:
            if self._attached and self._controller.ready:
                self.refresh(self._controller.store.state, force=True)
        except Exception:
            log.debugWarning("Voice Prompter 2 打开菜单刷新状态失败", exc_info=True)
        event.Skip()

    def _on_state_changed(self, _previous: AppState, current: AppState) -> None:
        if self._attached:
            wx.CallAfter(self.refresh, current, False)

    @staticmethod
    def _apply_item(menu: wx.Menu, item: wx.MenuItem, label: str | None = None, enabled: bool | None = None) -> None:
        if menu is None or item is None:
            return
        item_id = item.GetId()
        is_sub = item.IsSubMenu()
        if label is not None:
            try:
                item.SetItemLabel(label)
            except Exception:
                pass
            if not is_sub:
                try:
                    menu.SetLabel(item_id, label)
                except Exception:
                    pass
        if enabled is not None:
            flag = bool(enabled)
            try:
                item.Enable(flag)
            except Exception:
                pass
            if not is_sub:
                try:
                    menu.Enable(item_id, flag)
                except Exception:
                    pass

    def refresh(self, state: AppState, force: bool = False) -> None:
        if not self._attached or self._menu is None or self._parent is None or self._submenu_item is None:
            return
        view = compute_menu_view(state)
        if not force and view == self._cache:
            return
        self._cache = view
        self._apply_item(self._parent, self._submenu_item, label=view["submenu_label"])
        self._apply_item(self._menu, self._items["status"], label=view["status_label"], enabled=False)
        self._apply_item(self._menu, self._items["follow"], label=view["follow_label"], enabled=view["follow_enabled"])
        self._apply_item(self._menu, self._items["pause"], label=view["pause_label"], enabled=view["pause_enabled"])
        self._apply_item(self._menu, self._items["sing_search"], label=view["sing_search_label"], enabled=view["sing_search_enabled"])
        self._apply_item(self._menu, self._items["search_dialog"], enabled=view["search_enabled"])
        self._apply_item(self._menu, self._items["open_file"], enabled=view["capture_enabled"])
        self._apply_item(self._menu, self._items["capture"], enabled=view["capture_enabled"])
        self._apply_item(self._menu, self._items["restore"], enabled=view["restore_enabled"])
        self._apply_item(self._menu, self._items["center"], enabled=view["center_enabled"])

    def detach(self) -> None:
        """绝不 Remove/Destroy 菜单对象，只解绑事件与释放引用。"""
        self._attached = False
        if self._unsubscribe is not None:
            try:
                self._unsubscribe()
            except Exception:
                pass
            self._unsubscribe = None
        for target in (getattr(gui.mainFrame, "sysTrayIcon", None), gui.mainFrame):
            if target is not None:
                try:
                    target.Unbind(wx.EVT_MENU_OPEN, handler=self._on_menu_open)
                except Exception:
                    pass
        self._items.clear()
        self._submenu_item = None
        self._menu = None
        self._parent = None
