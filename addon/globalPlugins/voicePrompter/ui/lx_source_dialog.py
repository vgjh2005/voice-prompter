"""LX Music 自定义音源管理对话框（支持 GitHub 仓库追踪同步、本地 .js 导入、在线更新与平台/资源格式简介，100% NVDA 无障碍）。"""
from __future__ import annotations

import wx
from gui import guiHelper

DEFAULT_REPO_URL = ""


class LxSourceDialog(wx.Dialog):
    def __init__(self, parent, controller):
        super().__init__(
            parent,
            title="Voice Prompter — LX Music 自定义音源管理",
            size=(820, 620),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self._ctrl = controller
        self._closed = False
        self._sources: list[dict] = []
        self._repo_initialized = False

        helper = guiHelper.BoxSizerHelper(self, orientation=wx.VERTICAL)

        intro = wx.StaticText(
            self,
            label=(
                "支持追踪 GitHub 音源仓库自动获取可用源、自动发现更新并提取可复用在线地址，也支持导入本地 .js 文件。\n"
                "详情简介会自动展示每个接口支持的平台、可下载资源格式（如 128k/320k MP3、FLAC 无损）以及可复用在线链接。"
            ),
        )
        helper.addItem(intro)

        # 1. GitHub 音源库追踪同步行
        repo_row = wx.BoxSizer(wx.HORIZONTAL)
        repo_label = wx.StaticText(self, label="追踪音源仓库(&G)：")
        self.repo_input = wx.TextCtrl(self, value=DEFAULT_REPO_URL, style=wx.TE_PROCESS_ENTER, size=(380, -1))
        self.repo_input.SetName("追踪音源仓库网址")
        self.repo_input.SetHint("输入要追踪的 GitHub 音源仓库网址，回车或点击“同步追踪仓库并获取可用源”")
        self.repo_input.Bind(wx.EVT_TEXT_ENTER, self._on_sync_repo)
        repo_row.Add(repo_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        repo_row.Add(self.repo_input, 1, wx.EXPAND | wx.RIGHT, 8)

        self.sync_repo_btn = wx.Button(self, label="同步追踪仓库并获取可用源(&S)")
        self.sync_repo_btn.Bind(wx.EVT_BUTTON, self._on_sync_repo)
        repo_row.Add(self.sync_repo_btn, 0, wx.RIGHT, 8)

        self.update_all_btn = wx.Button(self, label="一键检查全部更新(&A)")
        self.update_all_btn.Bind(wx.EVT_BUTTON, self._on_update_all)
        repo_row.Add(self.update_all_btn, 0)
        helper.addItem(repo_row, flag=wx.EXPAND)

        # 2. 单个在线脚本网址导入行
        url_row = wx.BoxSizer(wx.HORIZONTAL)
        self.url_input = wx.TextCtrl(self, style=wx.TE_PROCESS_ENTER, size=(460, -1))
        self.url_input.SetName("单个 LX 音源在线脚本网址")
        self.url_input.SetHint("输入单个 .js 音源脚本的 http(s) 网址，回车或点击“从网址导入”")
        self.url_input.Bind(wx.EVT_TEXT_ENTER, self._on_import_url)
        url_label = wx.StaticText(self, label="单个脚本网址(&U)：")
        url_row.Add(url_label, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        url_row.Add(self.url_input, 1, wx.EXPAND | wx.RIGHT, 8)
        self.import_url_btn = wx.Button(self, label="从网址导入(&D)")
        self.import_url_btn.Bind(wx.EVT_BUTTON, self._on_import_url)
        url_row.Add(self.import_url_btn, 0)
        helper.addItem(url_row, flag=wx.EXPAND)

        # 3. 音源操作按钮行
        action_row = wx.BoxSizer(wx.HORIZONTAL)
        self.import_file_btn = wx.Button(self, label="导入本地 .js 文件(&I)…")
        self.import_file_btn.Bind(wx.EVT_BUTTON, self._on_import_file)
        action_row.Add(self.import_file_btn, 0, wx.RIGHT, 8)

        self.copy_url_btn = wx.Button(self, label="复制可复用在线地址(&Y)")
        self.copy_url_btn.Bind(wx.EVT_BUTTON, self._on_copy_url)
        action_row.Add(self.copy_url_btn, 0, wx.RIGHT, 8)

        self.update_btn = wx.Button(self, label="更新选中源(&R)")
        self.update_btn.Bind(wx.EVT_BUTTON, self._on_update_selected)
        action_row.Add(self.update_btn, 0, wx.RIGHT, 8)

        self.toggle_btn = wx.Button(self, label="启用/禁用选中源(&E)")
        self.toggle_btn.Bind(wx.EVT_BUTTON, self._on_toggle_selected)
        action_row.Add(self.toggle_btn, 0, wx.RIGHT, 8)

        self.test_btn = wx.Button(self, label="重新校验(&T)")
        self.test_btn.Bind(wx.EVT_BUTTON, self._on_test_selected)
        action_row.Add(self.test_btn, 0, wx.RIGHT, 8)

        self.remove_btn = wx.Button(self, label="删除选中源(&X)")
        self.remove_btn.Bind(wx.EVT_BUTTON, self._on_remove_selected)
        action_row.Add(self.remove_btn, 0)
        helper.addItem(action_row)

        self.status_label = helper.addItem(wx.StaticText(self, label="正在读取已导入的 LX 自定义音源列表…"))

        list_box = wx.BoxSizer(wx.VERTICAL)
        list_box.Add(wx.StaticText(self, label="已导入的 LX 自定义音源列表(&L)："), 0, wx.BOTTOM, 4)
        self.source_list = wx.ListBox(self, style=wx.LB_SINGLE, size=(-1, 160))
        self.source_list.SetName("已导入的 LX 自定义音源列表")
        self.source_list.Bind(wx.EVT_LISTBOX, self._on_select)
        list_box.Add(self.source_list, 1, wx.EXPAND | wx.BOTTOM, 8)

        list_box.Add(wx.StaticText(self, label="音源简介、支持平台与可下载资源格式(&V)："), 0, wx.BOTTOM, 4)
        self.detail_box = wx.TextCtrl(
            self,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP | wx.HSCROLL,
            size=(-1, 165),
        )
        self.detail_box.SetName("音源简介、支持平台与可下载资源格式")
        list_box.Add(self.detail_box, 0, wx.EXPAND)
        helper.addItem(list_box, proportion=1, flag=wx.EXPAND)

        btn_row = wx.BoxSizer(wx.HORIZONTAL)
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
        self._update_buttons(False)
        self.CenterOnScreen()
        self._ctrl.lx_list_sources()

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
            self._ctrl.on_lx_dialog_closed(self)
        except Exception:
            pass
        self.Destroy()

    def _update_buttons(self, has_selection: bool) -> None:
        self.copy_url_btn.Enable(has_selection)
        self.update_btn.Enable(has_selection)
        self.toggle_btn.Enable(has_selection)
        self.test_btn.Enable(has_selection)
        self.remove_btn.Enable(has_selection)

    def _selected_entry(self) -> dict | None:
        sel = self.source_list.GetSelection()
        if sel == wx.NOT_FOUND or not (0 <= sel < len(self._sources)):
            return None
        return self._sources[sel]

    def show_status(self, text: str) -> None:
        if not self._closed:
            self.status_label.SetLabel(text)

    def show_sources(
        self,
        sources: list[dict],
        node_available: bool = True,
        summary: str = "",
        tracked_repos: list[str] | None = None,
    ) -> None:
        if self._closed:
            return
        if tracked_repos and not self._repo_initialized:
            self.repo_input.SetValue(str(tracked_repos[0]))
            self._repo_initialized = True
        prev_sel = self.source_list.GetSelection()
        self._sources = list(sources or [])
        self.source_list.Clear()
        for idx, item in enumerate(self._sources, 1):
            state = "已启用" if item.get("enabled") else "已禁用"
            init_tag = "可用" if item.get("init_ok") else "不可用"
            plats = item.get("platforms_summary") or ",".join((item.get("sources") or {}).keys()) or "未声明"
            fmts = item.get("formats_summary") or "默认音质"
            ver = item.get("version") or "未知"
            self.source_list.Append(
                f"{idx}. {item.get('name', '未命名')}（{ver}，{state}/{init_tag}｜平台：{plats}｜格式：{fmts}）"
            )
        if summary:
            self.status_label.SetLabel(summary)
        elif not node_available:
            self.status_label.SetLabel("警告：未检测到 Node.js，请先安装 Node.js 才能运行 LX Music 自定义 JS 音源。")
        else:
            self.status_label.SetLabel(f"共已导入 {len(self._sources)} 个 LX 自定义音源。")
        if self._sources:
            target = prev_sel if 0 <= prev_sel < len(self._sources) else 0
            self.source_list.SetSelection(target)
            self._update_detail(target)
            self._update_buttons(True)
        else:
            self.detail_box.SetValue(
                "尚未导入任何 LX 自定义音源。\n"
                "可以直接点击“同步追踪仓库并获取可用源”自动从 GitHub 仓库拉取，或导入本地 .js 音源文件。"
            )
            self._update_buttons(False)

    def _update_detail(self, idx: int) -> None:
        if not (0 <= idx < len(self._sources)):
            return
        item = self._sources[idx]
        plats = item.get("platforms_summary") or "未声明"
        fmts = item.get("formats_summary") or "未声明"
        cap_lines = item.get("capability_lines") or ""
        lines = [
            f"名称：{item.get('name', '')}    版本：{item.get('version', '未知')}    作者：{item.get('author') or '未知'}",
            f"状态：{'已启用' if item.get('enabled') else '已禁用'}    校验：{'可用' if item.get('init_ok') else '不可用'}    更新时间：{item.get('updated_at', '')}",
            f"支持平台：{plats}",
            f"可下载资源格式：{fmts}",
        ]
        if cap_lines:
            lines.append("分平台支持详情：")
            lines.append(cap_lines)
        if item.get("description"):
            lines.append(f"源脚本简介：{item.get('description')}")
        if item.get("update_url"):
            lines.append(f"可复用在线地址：{item.get('update_url')}")
        mirrors = [u for u in (item.get("mirror_urls") or []) if u and u != item.get("update_url")]
        if mirrors:
            lines.append("备选在线镜像地址：")
            for m in mirrors:
                lines.append(f"  - {m}")
        if item.get("repo_url"):
            lines.append(f"所属追踪仓库：{item.get('repo_url')}")
        if item.get("homepage"):
            lines.append(f"主页：{item.get('homepage')}")
        if item.get("last_error"):
            lines.append(f"最近错误：{item.get('last_error')}")
        if item.get("script_path"):
            lines.append(f"本地缓存：{item.get('script_path')}")
        self.detail_box.SetValue("\n".join(lines))
        self.toggle_btn.SetLabel("禁用选中源(&E)" if item.get("enabled") else "启用选中源(&E)")
        self.copy_url_btn.Enable(bool(item.get("update_url") or item.get("mirror_urls")))

    def _on_select(self, _event) -> None:
        sel = self.source_list.GetSelection()
        if sel != wx.NOT_FOUND:
            self._update_detail(sel)
            self._update_buttons(True)

    def _on_sync_repo(self, _event) -> None:
        repo = self.repo_input.GetValue().strip()
        if not repo:
            self._ctrl.announce("请先输入要追踪的 GitHub 音源仓库网址")
            self.repo_input.SetFocus()
            return
        self.status_label.SetLabel(f"正在追踪并同步仓库：{repo}…")
        self._ctrl.lx_sync_repo(repo)

    def _on_update_all(self, _event) -> None:
        self.status_label.SetLabel("正在一键检查并更新全部在线音源…")
        self._ctrl.lx_update_all()

    def _on_copy_url(self, _event) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        url = str(entry.get("update_url") or "").strip()
        if not url:
            mirrors = entry.get("mirror_urls") or []
            url = str(mirrors[0]).strip() if mirrors else ""
        if not url:
            self._ctrl.announce("该音源为本地文件导入，没有可复用的在线地址")
            return
        copied = False
        try:
            import api
            copied = bool(api.copyToClip(url))
        except Exception:
            copied = False
        if not copied:
            try:
                if wx.TheClipboard.Open():
                    wx.TheClipboard.SetData(wx.TextDataObject(url))
                    wx.TheClipboard.Close()
                    copied = True
            except Exception:
                copied = False
        if copied:
            self._ctrl.announce(f"已复制「{entry.get('name', '')}」的可复用在线地址到剪贴板")
            self.status_label.SetLabel(f"已复制可复用在线地址：{url}")
        else:
            self._ctrl.announce("复制到剪贴板失败")

    def _on_import_file(self, _event) -> None:
        with wx.FileDialog(
            self,
            message="选择 LX Music 自定义音源脚本 (.js)",
            wildcard="LX 音源脚本 (*.js)|*.js|所有文件 (*.*)|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        ) as dlg:
            if dlg.ShowModal() != wx.ID_OK:
                return
            path = dlg.GetPath()
        url_hint = self.url_input.GetValue().strip()
        self.status_label.SetLabel(f"正在导入并校验音源文件：{path}…")
        self._ctrl.lx_import_file(path, update_url=url_hint)

    def _on_import_url(self, _event) -> None:
        url = self.url_input.GetValue().strip()
        if not url:
            self._ctrl.announce("请先输入在线 .js 音源脚本的网址")
            self.url_input.SetFocus()
            return
        self.status_label.SetLabel(f"正在从在线地址下载并校验音源：{url}…")
        self._ctrl.lx_import_url(url)

    def _on_update_selected(self, _event) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        self.status_label.SetLabel(f"正在在线检查并更新「{entry.get('name', '')}」…")
        self._ctrl.lx_update_source(str(entry.get("id", "")))

    def _on_toggle_selected(self, _event) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        new_state = not bool(entry.get("enabled"))
        self._ctrl.lx_set_enabled(str(entry.get("id", "")), new_state)

    def _on_test_selected(self, _event) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        self.status_label.SetLabel(f"正在校验「{entry.get('name', '')}」…")
        self._ctrl.lx_test_source(str(entry.get("id", "")))

    def _on_remove_selected(self, _event) -> None:
        entry = self._selected_entry()
        if not entry:
            return
        self._ctrl.lx_remove_source(str(entry.get("id", "")))
