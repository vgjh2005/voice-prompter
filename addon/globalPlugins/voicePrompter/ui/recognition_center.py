"""Voice Prompter 2.0 统一语音识别与模型智能部署中心。

界面与交互设计：
1. 目录顺序：运行环境目录（先）→ 模型存放目录（后）→ 国内免代理镜像源 → 进度语音节流开关；
2. 5 档多选模型列表采用 NVDA 官方 `gui.nvdaControls.CustomCheckListBox`，完整朗读“已选中/未选中”；
3. 主按钮区精简为“一键智能部署所选模型”“取消任务”“其他选项(&O)…”：
   导入离线包/文件夹、按硬件推荐勾选、应用目录并刷新、删除所选模型、清理安装缓存全部收入“其他选项”上下文菜单
   （点击按钮或在模型列表按菜单键 / Shift+F10 均可呼出）；
4. 实时详细进度展示区（当前阶段描述 + 标准 `wx.Gauge` 进度条 + 全宽不短换行详情日志框），
   精确呈现“正在下载/正在解压/正在复制/正在校验/正在安装/正在部署”与百分比。
"""
from __future__ import annotations

import re
import wx
from gui import guiHelper, nvdaControls

from .. import settings
from ..config import DOWNLOAD_MIRROR_LABELS

TIER_ORDER = ("low", "firered", "whisper", "medium", "high")
TIER_META = {
    "low": ("轻量档 — SenseVoiceSmall Q8", "sensevoice", "CPU 可用，演讲/日常推荐"),
    "firered": ("FireRedASR-AED-L int8", "firered", "中文/带伴奏演唱字准率强项，免 PyTorch"),
    "whisper": ("Faster-Whisper Large-v3-Turbo", "whisper", "英日韩与中英混唱强项，免 PyTorch"),
    "medium": ("平衡档 — Qwen3-ASR 0.6B", "qwen", "需 CUDA 完整依赖，中粤唱歌推荐"),
    "high": ("高精度档 — Qwen3-ASR 1.7B", "qwen", "需 CUDA 完整依赖，8GB 显存强推"),
}
TIER_SHORT = {
    "low": "轻量档",
    "firered": "FireRedASR",
    "whisper": "Whisper Turbo",
    "medium": "平衡档",
    "high": "高精度档",
}
_PCT_RE = re.compile(r"(\d{1,3})\s*%")


class RecognitionCenterDialog(wx.Dialog):
    def __init__(self, parent, controller, initial_section: str = "overview"):
        super().__init__(
            parent,
            title="Voice Prompter — 语音识别与模型智能部署",
            size=(900, 720),
            style=wx.DEFAULT_DIALOG_STYLE | wx.RESIZE_BORDER,
        )
        self.SetMinSize((780, 620))
        self._ctrl = controller
        self._closed = False
        self._testing = False
        self._deploying = False
        self._models: dict = {}
        self._runtime: dict = {}
        self._user_touched_checks = False
        self._summary_lines: list[str] = []
        self._log_lines: list[str] = []

        root = wx.BoxSizer(wx.VERTICAL)
        self.notebook = wx.Notebook(self)
        self.notebook.SetName("语音识别与模型智能部署分组")
        self._build_deploy_page()
        self._build_preflight_page()
        root.Add(self.notebook, 1, wx.EXPAND | wx.ALL, 8)

        bottom = wx.BoxSizer(wx.HORIZONTAL)
        bottom.AddStretchSpacer()
        close_btn = wx.Button(self, wx.ID_ANY, label="关闭(&C)")
        close_btn.Bind(wx.EVT_BUTTON, lambda _e: self.Close())
        bottom.Add(close_btn, 0)
        root.Add(bottom, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 10)

        self.SetSizer(root)
        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.Bind(wx.EVT_CHAR_HOOK, self._on_char_hook)
        self.select_section(initial_section)
        self.CenterOnScreen()

        wx.CallAfter(self._ctrl.refresh_models)
        wx.CallAfter(self._ctrl.refresh_runtime_status)

    def _on_char_hook(self, event) -> None:
        if event.GetKeyCode() == wx.WXK_ESCAPE:
            self.Close()
            return
        event.Skip()

    def _on_close(self, _event) -> None:
        if self._closed:
            return
        self._closed = True
        if self._testing:
            try:
                self._ctrl.stop_input_test()
            except Exception:
                pass
        try:
            self._ctrl.on_recognition_center_closed(self)
        except Exception:
            pass
        self.Destroy()

    def select_section(self, section: str) -> None:
        idx = {"overview": 0, "models": 0, "runtime": 0, "deploy": 0, "preflight": 1}.get(section, 0)
        self.notebook.SetSelection(idx)

    @staticmethod
    def _add_wide_dir_row(parent, sizer: wx.BoxSizer, label: str, value: str, browse_label: str, on_browse) -> wx.TextCtrl:
        row = wx.BoxSizer(wx.HORIZONTAL)
        st = wx.StaticText(parent, label=label)
        ctrl = wx.TextCtrl(parent, value=value, size=(420, -1))
        clean = label.replace("(&M)", "").replace("(&E)", "").rstrip("：:").strip()
        ctrl.SetName(clean)
        btn = wx.Button(parent, label=browse_label)
        btn.Bind(wx.EVT_BUTTON, lambda _e: on_browse(ctrl))
        row.Add(st, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        row.Add(ctrl, 1, wx.EXPAND | wx.RIGHT, 8)
        row.Add(btn, 0)
        sizer.Add(row, 0, wx.EXPAND | wx.BOTTOM, 6)
        return ctrl

    # ---------- Tab 1: 模型与环境智能部署（统一单页） ----------
    def _build_deploy_page(self) -> None:
        page = wx.Panel(self.notebook)
        helper = guiHelper.BoxSizerHelper(page, orientation=wx.VERTICAL)
        main = wx.BoxSizer(wx.VERTICAL)

        # 1. 目录与镜像源配置区（先运行库目录，后模型存放目录；改完点部署立即生效）
        dir_box = wx.StaticBoxSizer(wx.VERTICAL, page, "运行环境、模型目录与网络镜像源（修改后点部署立即生效）")
        dir_inner = wx.BoxSizer(wx.VERTICAL)
        self.runtime_dir_ctrl = self._add_wide_dir_row(
            page, dir_inner, "识别运行环境目录（留空自动查找）(&E)：", str(settings.get("recognizerRuntimeDirectory") or ""),
            "浏览运行环境目录…", lambda c: self._browse_dir(c, "选择识别运行环境目录"),
        )
        self.model_dir_ctrl = self._add_wide_dir_row(
            page, dir_inner, "本地模型存放目录(&M)：", str(settings.get("modelDirectory") or ""),
            "浏览模型目录…", lambda c: self._browse_dir(c, "选择本地模型存放目录"),
        )

        mirror_row = wx.BoxSizer(wx.HORIZONTAL)
        mirror_lbl = wx.StaticText(page, label="下载镜像源(&G)：")
        self._mirror_keys = list(DOWNLOAD_MIRROR_LABELS.keys())
        self.mirror_choice = wx.Choice(page, choices=[DOWNLOAD_MIRROR_LABELS[k] for k in self._mirror_keys])
        cur_mirror = str(settings.get("downloadMirror") or "cn_direct")
        self.mirror_choice.SetSelection(self._mirror_keys.index(cur_mirror) if cur_mirror in self._mirror_keys else 0)
        self.mirror_choice.SetName("下载镜像源")
        self.mirror_choice.Bind(wx.EVT_CHOICE, self._on_mirror_changed)
        mirror_row.Add(mirror_lbl, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        mirror_row.Add(self.mirror_choice, 1, wx.EXPAND)
        dir_inner.Add(mirror_row, 0, wx.EXPAND | wx.BOTTOM, 6)

        self.announce_progress_cb = wx.CheckBox(
            page, label="部署与下载时按阶段与 25% 节点自动语音播报进度（不刷屏）(&V)",
        )
        self.announce_progress_cb.SetValue(bool(settings.get("announceDeployProgress")))
        self.announce_progress_cb.Bind(
            wx.EVT_CHECKBOX,
            lambda _e: settings.update({"announceDeployProgress": bool(self.announce_progress_cb.GetValue())}),
        )
        dir_inner.Add(self.announce_progress_cb, 0, wx.EXPAND)
        dir_box.Add(dir_inner, 1, wx.EXPAND | wx.ALL, 6)
        main.Add(dir_box, 0, wx.EXPAND | wx.BOTTOM, 8)

        # 2. 5 档多选模型区（NVDA 官方 CustomCheckListBox，完整朗读选中/未选中；支持菜单键呼出“其他选项”）
        lbl_models = wx.StaticText(page, label="勾选需要使用的识别模型（空格键多选，菜单键或右键可打开其他选项）(&S)：")
        main.Add(lbl_models, 0, wx.BOTTOM, 4)
        self.model_checklist = nvdaControls.CustomCheckListBox(page, choices=[
            f"{TIER_META[t][0]}（正在检测状态…）" for t in TIER_ORDER
        ], size=(-1, 126))
        self.model_checklist.SetName("勾选需要使用的识别模型（空格键勾选或取消，支持多选）")
        self.model_checklist.SetSelection(0)
        self.model_checklist.Bind(wx.EVT_CHECKLISTBOX, self._on_check_changed)
        self.model_checklist.Bind(wx.EVT_CONTEXT_MENU, self._on_open_other_menu)
        main.Add(self.model_checklist, 0, wx.EXPAND | wx.BOTTOM, 6)

        self.hardware_rec_label = wx.StaticText(page, label="硬件推荐：正在检测本机显卡与磁盘空间…")
        main.Add(self.hardware_rec_label, 0, wx.EXPAND | wx.BOTTOM, 3)

        self.plan_label = wx.StaticText(page, label="智能部署计划：正在检测本地模型与运行环境…")
        main.Add(self.plan_label, 0, wx.EXPAND | wx.BOTTOM, 8)

        # 3. 精简操作按钮栏（主按钮 + 取消 + “其他选项”上下文菜单按钮）
        btn_row = wx.BoxSizer(wx.HORIZONTAL)
        self.deploy_btn = wx.Button(page, label="一键智能部署所选模型(&D)")
        self.deploy_btn.Bind(wx.EVT_BUTTON, self._on_smart_deploy)
        self.cancel_btn = wx.Button(page, label="取消任务(&X)")
        self.cancel_btn.Enable(False)
        self.cancel_btn.Bind(wx.EVT_BUTTON, lambda _e: self._ctrl.cancel_deploy())
        self.other_btn = wx.Button(page, label="其他选项(&O)…")
        self.other_btn.Bind(wx.EVT_BUTTON, self._on_open_other_menu)
        for b in (self.deploy_btn, self.cancel_btn, self.other_btn):
            btn_row.Add(b, 0, wx.RIGHT, 8)
        main.Add(btn_row, 0, wx.EXPAND | wx.BOTTOM, 8)

        # 4. 实时详细进度展示区（当前动作与百分比文字 + 标准无障碍进度条 wx.Gauge）
        prog_box = wx.StaticBoxSizer(wx.VERTICAL, page, "实时下载与部署进度")
        prog_inner = wx.BoxSizer(wx.VERTICAL)
        self.progress_label = wx.StaticText(page, label="当前状态：空闲（勾选模型后点击“一键智能部署所选模型”即可开始）")
        self.progress_bar = wx.Gauge(page, range=100, style=wx.GA_HORIZONTAL | wx.GA_SMOOTH, size=(-1, 18))
        self.progress_bar.SetName("当前下载与部署进度")
        self.progress_bar.SetValue(0)
        prog_inner.Add(self.progress_label, 0, wx.EXPAND | wx.BOTTOM, 4)
        prog_inner.Add(self.progress_bar, 0, wx.EXPAND)
        prog_box.Add(prog_inner, 1, wx.EXPAND | wx.ALL, 6)
        main.Add(prog_box, 0, wx.EXPAND | wx.BOTTOM, 8)

        # 5. 全宽不短换行详情与完整进度日志框
        lbl_log = wx.StaticText(page, label="运行环境状态与详细进度日志(&L)：")
        main.Add(lbl_log, 0, wx.BOTTOM, 4)
        self.deploy_log = wx.TextCtrl(
            page,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP | wx.HSCROLL,
            size=(-1, 165),
        )
        self.deploy_log.SetName("运行环境状态与详细进度日志")
        main.Add(self.deploy_log, 1, wx.EXPAND)

        helper.addItem(main, proportion=1, flag=wx.EXPAND)
        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        page.SetSizer(outer)
        self.notebook.AddPage(page, "模型与环境智能部署")

    def _on_open_other_menu(self, _event) -> None:
        """弹出“其他选项”上下文菜单（导入离线包/文件夹、硬件推荐勾选、刷新、删模型、清缓存）。"""
        menu = wx.Menu()
        busy = self._deploying
        cache_mb = (self._runtime.get("wheelCacheBytes") or 0) / (1024 * 1024)
        cache_label = f"清理安装缓存与临时分片（当前 {cache_mb:.0f} MB，不删已装环境）(&U)…" if cache_mb >= 1.0 else "清理安装缓存与临时分片（不删已装环境）(&U)…"

        def add_item(label: str, handler, enabled: bool = True):
            item = menu.Append(wx.ID_ANY, label)
            item.Enable(enabled)
            menu.Bind(wx.EVT_MENU, handler, item)
            return item

        add_item("按本机硬件推荐勾选模型(&H)", self._on_apply_hw_recommend, enabled=not busy)
        add_item("应用目录并刷新检测(&R)", self._on_apply_and_refresh, enabled=not busy)
        menu.AppendSeparator()
        add_item("导入离线模型压缩包（.zip / .tar.gz）(&I)…", self._on_import_archive, enabled=not busy)
        add_item("导入离线模型文件夹(&F)…", self._on_import_dir, enabled=not busy)
        menu.AppendSeparator()
        add_item("删除已勾选的本地模型(&K)…", self._on_delete_selected_models, enabled=not busy)
        add_item(cache_label, self._on_clear_cache, enabled=not busy)
        add_item("清空独立运行环境目录（还原为空文件夹）(&W)…", self._on_wipe_runtime_dir, enabled=not busy)

        try:
            self.other_btn.PopupMenu(menu)
        finally:
            menu.Destroy()

    def _selected_mirror(self) -> str:
        sel = self.mirror_choice.GetSelection()
        return self._mirror_keys[sel] if 0 <= sel < len(self._mirror_keys) else "cn_direct"

    def _on_mirror_changed(self, _event) -> None:
        settings.update({"downloadMirror": self._selected_mirror()})

    def _browse_dir(self, ctrl: wx.TextCtrl, title: str) -> None:
        start = ctrl.GetValue().strip() or ""
        with wx.DirDialog(self, title, defaultPath=start) as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                ctrl.SetValue(dlg.GetPath())
                self._on_apply_and_refresh(None)

    def _checked_tiers(self) -> list[str]:
        return [TIER_ORDER[i] for i in range(len(TIER_ORDER)) if self.model_checklist.IsChecked(i)]

    def _focused_tier(self) -> str:
        sel = self.model_checklist.GetSelection()
        if 0 <= sel < len(TIER_ORDER):
            return TIER_ORDER[sel]
        checked = self._checked_tiers()
        return checked[0] if checked else "low"

    def _recommended_tiers(self) -> list[str]:
        rec = self._runtime.get("recommendation") or {}
        tiers = [t for t in (rec.get("tiers") or []) if t in TIER_ORDER]
        if tiers:
            return tiers
        gpu = self._runtime.get("gpu") or {}
        vram = float(gpu.get("vramGiB") or 0.0)
        if gpu.get("cudaAvailable") and vram >= 7.0:
            return ["high"]
        if gpu.get("cudaAvailable") and vram >= 4.0:
            return ["medium"]
        return ["low"]

    def _on_apply_hw_recommend(self, _event) -> None:
        rec = set(self._recommended_tiers())
        self._user_touched_checks = True
        for i, t in enumerate(TIER_ORDER):
            self.model_checklist.Check(i, t in rec)
        self._update_smart_plan_label()
        names = "、".join(TIER_SHORT[t] for t in TIER_ORDER if t in rec)
        self._ctrl.announce(f"已按本机硬件推荐勾选：{names}")

    def _on_check_changed(self, event) -> None:
        self._user_touched_checks = True
        self._update_smart_plan_label()
        # 必须调用 Skip()，否则会拦截 CustomCheckListBox.notifyIAccessible 的 STATECHANGE 无障碍通知！
        event.Skip()

    def _update_smart_plan_label(self) -> None:
        if self._closed:
            return
        selected = self._checked_tiers()
        if not selected:
            self.plan_label.SetLabel("智能部署计划：尚未勾选任何模型（请在上方列表按空格勾选所需档位）。")
            return

        needs_sherpa = any(TIER_META[t][1] in {"sensevoice", "firered"} for t in selected)
        needs_whisper = any(TIER_META[t][1] == "whisper" for t in selected)
        needs_qwen = any(TIER_META[t][1] == "qwen" for t in selected)

        base_ok = bool(
            self._runtime.get("baseReady") or self._runtime.get("sherpaReady")
            or self._runtime.get("coreReady") or self._runtime.get("whisperReady")
            or self._runtime.get("qwenReady") or self._runtime.get("fullReady")
        )
        sherpa_ok = bool(self._runtime.get("sherpaReady") if "sherpaReady" in self._runtime else self._runtime.get("coreReady"))
        whisper_ok = bool(self._runtime.get("whisperReady"))
        qwen_ok = bool(self._runtime.get("qwenReady") if "qwenReady" in self._runtime else self._runtime.get("fullReady"))

        steps: list[str] = []
        est_rt_bytes = 0
        if self._runtime.get("uninitialized"):
            steps.append("从零下载独立 Python 3.13.5 + pip（约 12 MB）")
            est_rt_bytes += int(15 * (1024 ** 2))
        if not base_ok:
            steps.append("安装公共音频基础包（约 15 MB）")
            est_rt_bytes += int(0.02 * (1024 ** 3))
        if needs_sherpa and not sherpa_ok:
            steps.append("安装 ONNX 引擎（sherpa-onnx，约 21 MB）")
            est_rt_bytes += int(0.03 * (1024 ** 3))
        if needs_whisper and not whisper_ok:
            steps.append("安装 Faster-Whisper 轻量引擎（约 80 MB）")
            est_rt_bytes += int(0.08 * (1024 ** 3))
        if needs_qwen and not qwen_ok:
            steps.append("8 线程安装 Qwen3-ASR 完整 CUDA 引擎")
            est_rt_bytes += int(3.0 * (1024 ** 3))

        missing = [t for t in selected if not (self._models.get(t) or {}).get("valid")]
        total_model_bytes = sum(int((self._models.get(t) or {}).get("totalBytes") or 0) for t in missing)
        sel_str = "、".join(TIER_SHORT[t] for t in selected)
        if missing:
            mb = total_model_bytes / (1024 * 1024)
            size_str = f"{mb / 1024:.2f} GB" if mb >= 1024 else f"{mb:.0f} MB"
            miss_str = "、".join(TIER_SHORT[t] for t in missing)
            steps.append(f"8 线程下载 {miss_str}（约 {size_str}）")

        if not steps:
            self.plan_label.SetLabel(f"智能部署计划：已选 {sel_str} — 所需运行库与模型文件均已就绪，无需重复下载。")
        else:
            est_total = total_model_bytes + est_rt_bytes
            tot_gb = est_total / (1024 ** 3)
            tot_str = f"{tot_gb:.2f} GB" if tot_gb >= 1.0 else f"{est_total / (1024 ** 2):.0f} MB"
            disk_free = float(self._runtime.get("diskFreeGiB") or 0.0)
            disk_note = f"，磁盘可用 {disk_free:.1f} GiB" if disk_free > 0 else ""
            warn = "（注意：可用空间偏紧！）" if (disk_free > 0 and disk_free < tot_gb + 0.8) else ""
            self.plan_label.SetLabel(
                f"智能部署计划：已选 {sel_str} → {'；'.join(steps)}（预计总下载约 {tot_str}{disk_note}）{warn}。"
            )

    def _set_progress(self, message: str, percent: int | None = None, *, replace_prefix: str = "") -> None:
        """统一更新当前任务进度标签、wx.Gauge 进度条以及详细进度日志。"""
        if self._closed or not message:
            return
        self.progress_label.SetLabel(f"当前进度：{message}")
        if percent is None:
            m = _PCT_RE.search(message)
            if m:
                percent = int(m.group(1))
        if percent is not None:
            self.progress_bar.SetValue(max(0, min(100, int(percent))))
        elif self._deploying:
            self.progress_bar.Pulse()

        if replace_prefix and self._log_lines and self._log_lines[-1].startswith(replace_prefix):
            self._log_lines[-1] = message
        else:
            self._log_lines.append(message)
        self._refresh_deploy_text()

    def _refresh_deploy_text(self) -> None:
        if self._closed:
            return
        lines = list(self._summary_lines)
        if self._log_lines:
            if lines:
                lines.append("")
                lines.append("详细操作与下载进度日志：")
            lines.extend(self._log_lines[-100:])
        self.deploy_log.SetValue("\n".join(lines))
        if self._log_lines:
            self.deploy_log.ShowPosition(self.deploy_log.GetLastPosition())

    def append_deploy_log(self, text: str) -> None:
        if self._closed or not text:
            return
        self._set_progress(str(text))

    def _set_busy(self, busy: bool) -> None:
        self._deploying = busy
        self.deploy_btn.Enable(not busy)
        self.other_btn.Enable(not busy)
        self.cancel_btn.Enable(busy)

    def _on_apply_and_refresh(self, _event) -> None:
        model_dir = self.model_dir_ctrl.GetValue().strip()
        runtime_dir = self.runtime_dir_ctrl.GetValue().strip()
        self.progress_label.SetLabel("当前进度：正在应用目录并刷新检测本地运行环境与模型…")
        self._ctrl.apply_deployment_directories(
            model_dir, runtime_dir, verify_hash=False, announce_change=True,
        )

    def _on_smart_deploy(self, _event) -> None:
        tiers = self._checked_tiers()
        if not tiers:
            self.progress_label.SetLabel("当前进度：请先在上方列表中按空格勾选至少一个需要使用的模型！")
            self._ctrl.announce("请先至少勾选一个需要使用的识别模型")
            return
        plan_text = self.plan_label.GetLabel()
        ans = wx.MessageBox(
            f"请确认本次智能部署内容：\n\n{plan_text}\n\n确认开始吗？",
            "确认智能部署清单",
            wx.YES_NO | wx.YES_DEFAULT | wx.ICON_QUESTION,
            self,
        )
        if ans != wx.YES:
            return
        model_dir = self.model_dir_ctrl.GetValue().strip()
        runtime_dir = self.runtime_dir_ctrl.GetValue().strip()
        mirror = self._selected_mirror()
        self._log_lines = []
        self._set_busy(True)
        self.progress_bar.SetValue(0)
        self._set_progress("正在应用目录配置并准备启动智能部署…", percent=0)
        self._ctrl.start_smart_deploy(tiers, model_dir, runtime_dir, mirror=mirror)

    def _on_delete_selected_models(self, _event) -> None:
        tiers = self._checked_tiers()
        if not tiers:
            self._ctrl.announce("请先勾选需要删除的模型")
            return
        present = [t for t in tiers if (self._models.get(t) or {}).get("presentBytes", 0) > 0 or (self._models.get(t) or {}).get("valid")]
        if not present:
            self._ctrl.announce("所选模型尚未下载，无需删除")
            return
        bytes_sum = sum(int((self._models.get(t) or {}).get("presentBytes") or 0) for t in present)
        names = "、".join(TIER_SHORT[t] for t in present)
        ans = wx.MessageBox(
            f"确定要删除本地已下载的 {names} 吗？\n此操作将释放约 {bytes_sum / (1024 * 1024):.0f} MB 磁盘空间，后续随时可重新下载。",
            "确认删除本地模型",
            wx.YES_NO | wx.NO_DEFAULT | wx.ICON_WARNING,
            self,
        )
        if ans != wx.YES:
            return
        self._set_progress(f"正在删除本地模型：{names}…")
        self._ctrl.delete_models(present, self.model_dir_ctrl.GetValue().strip(), self.runtime_dir_ctrl.GetValue().strip())

    def _on_clear_cache(self, _event) -> None:
        cache_mb = (self._runtime.get("wheelCacheBytes") or 0) / (1024 * 1024)
        ans = wx.MessageBox(
            f"确定要清理本地安装缓存（当前约 {cache_mb:.0f} MB）及中断下载的临时分片吗？\n清理后不影响已安装好的运行库与模型。",
            "确认清理安装缓存",
            wx.YES_NO | wx.YES_DEFAULT | wx.ICON_QUESTION,
            self,
        )
        if ans != wx.YES:
            return
        self._set_progress("正在清理安装缓存与临时分片…")
        self._ctrl.clear_deploy_cache(self.model_dir_ctrl.GetValue().strip(), self.runtime_dir_ctrl.GetValue().strip())

    def _on_wipe_runtime_dir(self, _event) -> None:
        rt_dir = self.runtime_dir_ctrl.GetValue().strip()
        ok_safe, target_or_err = self._ctrl.check_runtime_wipe_target(rt_dir)
        if not ok_safe:
            wx.MessageBox(target_or_err, "禁止清空此目录", wx.OK | wx.ICON_ERROR, self)
            return
        ans = wx.MessageBox(
            f"确定要彻底清空以下独立运行环境目录吗？\n\n{target_or_err}\n\n"
            "此操作会先停止识别后台，然后删除该目录内的全部 Python 与依赖包（将其还原为空文件夹，不影响本地模型文件）。\n"
            "清空后可随时点击“一键智能部署所选模型”从零重新搭建。",
            "确认清空独立运行环境目录",
            wx.YES_NO | wx.NO_DEFAULT | wx.ICON_WARNING,
            self,
        )
        if ans != wx.YES:
            return
        self._set_busy(True)
        self._set_progress(f"正在停止识别后台并清空运行环境目录：{target_or_err}…", percent=20)
        self._ctrl.wipe_runtime_env(self.model_dir_ctrl.GetValue().strip(), rt_dir)

    def _on_import_archive(self, _event) -> None:
        tier = self._focused_tier()
        with wx.FileDialog(self, "选择模型离线压缩包", wildcard="压缩包 (*.zip;*.tar.gz;*.tgz)|*.zip;*.tar.gz;*.tgz") as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                model_dir = self.model_dir_ctrl.GetValue().strip()
                runtime_dir = self.runtime_dir_ctrl.GetValue().strip()
                self._set_busy(True)
                self._set_progress(f"正在准备解压并导入 {TIER_SHORT.get(tier, tier)} 离线压缩包：{dlg.GetPath()}", percent=0)
                self._ctrl.apply_deployment_directories(
                    model_dir, runtime_dir,
                    on_ready=lambda p=dlg.GetPath(), t=tier: self._ctrl.import_model(t, p),
                )

    def _on_import_dir(self, _event) -> None:
        tier = self._focused_tier()
        with wx.DirDialog(self, "选择离线模型文件夹") as dlg:
            if dlg.ShowModal() == wx.ID_OK:
                model_dir = self.model_dir_ctrl.GetValue().strip()
                runtime_dir = self.runtime_dir_ctrl.GetValue().strip()
                self._set_busy(True)
                self._set_progress(f"正在校验并复制导入 {TIER_SHORT.get(tier, tier)} 离线文件夹：{dlg.GetPath()}", percent=0)
                self._ctrl.apply_deployment_directories(
                    model_dir, runtime_dir,
                    on_ready=lambda p=dlg.GetPath(), t=tier: self._ctrl.import_model(t, p),
                )

    def _rebuild_model_checklist(self) -> None:
        if self._closed or not self._models:
            return
        prev_sel = self.model_checklist.GetSelection()
        prev_checked = {TIER_ORDER[i] for i in range(len(TIER_ORDER)) if self.model_checklist.IsChecked(i)}
        rec_set = set(self._recommended_tiers()) if self._runtime else set()

        rt_names = {
            "sensevoice": "共用轻量核心依赖(sherpa-onnx)",
            "firered": "共用轻量核心依赖(sherpa-onnx)",
            "whisper": "Whisper 轻量引擎",
            "qwen": "完整 CUDA 依赖",
        }
        items = []
        for tier in TIER_ORDER:
            info = self._models.get(tier) or {}
            title, rt_kind, note = TIER_META[tier]
            rec_tag = "[硬件推荐] " if tier in rec_set else ""
            state = "已就绪" if info.get("valid") else (info.get("reason") or "未下载")
            rt_name = rt_names.get(rt_kind, rt_kind)
            rt_state = "已就绪" if info.get("runtimeReady") else "将自动安装"
            size_mb = (info.get("totalBytes") or 0) / (1024 * 1024)
            size_str = f"{size_mb / 1024:.2f} GB" if size_mb >= 1024 else f"{size_mb:.0f} MB"
            items.append(f"{rec_tag}{title}（约 {size_str}，{note}）— 模型：{state}；{rt_name}：{rt_state}")

        self.model_checklist.Set(items)
        # 绝不在用户不知情时静默预勾选任何模型（防止列表底部的硬件推荐项被误连带下载 CUDA PyTorch）；
        # 初次打开全部默认未选中，用户手动勾选后保留用户的勾选状态。
        if self._user_touched_checks:
            for i, t in enumerate(TIER_ORDER):
                self.model_checklist.Check(i, t in prev_checked)
        else:
            for i in range(len(TIER_ORDER)):
                self.model_checklist.Check(i, False)
        self.model_checklist.SetSelection(prev_sel if 0 <= prev_sel < len(items) else 0)
        self._update_smart_plan_label()

    def show_models(self, models: dict) -> None:
        if self._closed:
            return
        self._models = dict(models or {})
        self._rebuild_model_checklist()

    def show_runtime_status(self, status: dict) -> None:
        if self._closed:
            return
        self._runtime = dict(status or {})
        gpu = self._runtime.get("gpu") or {}
        if gpu.get("cudaAvailable"):
            gpu_text = f"{gpu.get('name')}（{gpu.get('vramGiB')} GiB 显存，CUDA {gpu.get('cudaBuild') or ''} 已启用）"
        elif gpu.get("hardwareDetected"):
            gpu_text = f"硬件已检测到 {gpu.get('name')}（{gpu.get('vramGiB')} GiB 显存）；PyTorch CUDA 运行库尚未安装（勾选平衡/高精度档时自动安装）"
        else:
            gpu_text = "未检测到可用 NVIDIA GPU（可使用 CPU 轻量档 / FireRedASR / Whisper）"
        cache_mb = (self._runtime.get("wheelCacheBytes") or 0) / (1024 * 1024)
        rec = self._runtime.get("recommendation") or {}
        if rec.get("reason"):
            self.hardware_rec_label.SetLabel(f"硬件推荐：{rec['reason']}")
        if self._runtime.get("uninitialized"):
            target_dir = self._runtime.get("targetDir") or "（默认托管目录）"
            lines = [
                f"目标运行环境目录：{target_dir}（尚未初始化独立 Python，绝不借用本机其他目录的 Python）",
                "部署方式：点击“一键智能部署所选模型”后，将自动下载官方独立 Python 3.13.5（约 10.4 MB，国内镜像直连免代理）并从零引导安装 pip 与所选依赖。",
                f"目标盘可用空间：{self._runtime.get('diskFreeGiB', 0)} GiB",
            ]
        else:
            lines = [
                f"Python 解释器：{self._runtime.get('python', '')}（{self._runtime.get('pythonVersion', '')}，{self._runtime.get('pythonBits', 64)} 位）",
                f"公共音频基础包（numpy / sounddevice / soxr）：{'已就绪' if (self._runtime.get('baseReady') or self._runtime.get('coreReady')) else '未安装'}",
                f"ONNX 识别引擎（SenseVoice / FireRedASR 共用）：{'已就绪' if (self._runtime.get('sherpaReady') or self._runtime.get('coreReady')) else '未安装（仅勾选对应模型时安装）'}",
                f"Whisper 轻量引擎（Faster-Whisper）：{'已就绪' if self._runtime.get('whisperReady') else '未安装（仅勾选 Whisper Turbo 时安装）'}",
                f"Qwen 完整 CUDA 引擎（Qwen3-ASR）：{'已就绪' if (self._runtime.get('qwenReady') or self._runtime.get('fullReady')) else '未安装（仅勾选平衡/高精度档时安装）'}",
                f"GPU 加速状态：{gpu_text}",
                f"运行环境盘可用空间：{self._runtime.get('diskFreeGiB', 0)} GiB；安装缓存占用：{cache_mb:.1f} MB",
                "核心依赖包：" + "；".join(
                    f"{name}={'已安装 ' + str(pkg.get('version') or '') if pkg.get('verified') else '未安装'}"
                    for name, pkg in (self._runtime.get("packages") or {}).items()
                ),
            ]
        self._summary_lines = lines
        self._refresh_deploy_text()
        self._rebuild_model_checklist()
        if not self._deploying:
            self.progress_label.SetLabel("当前进度：就绪（勾选模型后点击“一键智能部署所选模型”，或在“其他选项”中选择导入与清理）")

    def show_runtime_progress(self, text: str) -> None:
        if not self._closed and text:
            prefix = "正在 8 线程下载 CUDA PyTorch" if "8 线程下载 CUDA PyTorch" in text else ""
            self._set_progress(text, replace_prefix=prefix)

    def show_download_progress(self, event: dict) -> None:
        if self._closed:
            return
        tier = event.get("tier", "")
        fname = event.get("file", "")
        pct = int(event.get("percent") or 0)
        stage = str(event.get("stage") or "downloading")
        explicit_msg = str(event.get("message") or "")
        if explicit_msg:
            self._set_progress(explicit_msg, percent=pct)
            return
        done_mb = (event.get("downloadedBytes") or 0) / (1024 * 1024)
        tot_mb = (event.get("totalBytes") or 0) / (1024 * 1024)
        t_name = TIER_SHORT.get(tier, tier)
        prefix = f"正在 8 线程下载 {t_name} — {fname}："
        msg = f"{prefix}{pct}%（{done_mb:.1f} / {tot_mb:.1f} MiB）"
        self._set_progress(msg, percent=pct, replace_prefix=prefix)

    def show_import_progress(self, event: dict) -> None:
        if self._closed:
            return
        msg = str(event.get("message") or "")
        pct = event.get("percent")
        if msg:
            self._set_progress(msg, percent=int(pct) if pct is not None else None)

    def show_task_finished(self, message: str) -> None:
        if self._closed:
            return
        self._set_busy(False)
        self._set_progress(message, percent=100)

    def show_deploy_progress(self, event: dict) -> None:
        if self._closed:
            return
        msg = str(event.get("message") or "")
        pct = event.get("percent")
        if msg:
            prefix = ""
            if msg.startswith("下载独立 Python "):
                prefix = "下载独立 Python "
            elif msg.startswith("正在解压独立 Python "):
                prefix = "正在解压独立 Python "
            elif msg.startswith("正在下载 pip 引导包"):
                prefix = "正在下载 pip 引导包"
            self._set_progress(msg, percent=int(pct) if pct is not None else None, replace_prefix=prefix)

    def show_deploy_complete(self, event: dict) -> None:
        if self._closed:
            return
        self._set_busy(False)
        if event.get("runtime"):
            self.show_runtime_status(event["runtime"])
        if event.get("models"):
            self.show_models(event["models"])
        msg = str(event.get("message") or "智能部署已结束")
        self._set_progress(msg, percent=100 if event.get("ok") else 0)

    def show_deploy_error(self, message: str) -> None:
        if self._closed:
            return
        self._set_busy(False)
        msg = f"部署失败：{message}" if message else "部署失败"
        self._set_progress(msg, percent=0)

    def show_space_cleaned(self, event: dict) -> None:
        if self._closed:
            return
        if event.get("runtime"):
            self.show_runtime_status(event["runtime"])
        if event.get("models"):
            self.show_models(event["models"])
        msg = str(event.get("message") or "空间清理完成")
        self._set_progress(msg, percent=100)

    # ---------- Tab 2: 话筒采集与识别预检 ----------
    def _build_preflight_page(self) -> None:
        page = wx.Panel(self.notebook)
        helper = guiHelper.BoxSizerHelper(page, orientation=wx.VERTICAL)
        main = wx.BoxSizer(wx.VERTICAL)

        self.test_status = wx.StaticText(page, label="点击“开始采集并识别”，对着话筒说几句话或轻唱两句，再点击停止即可验收麦克风与模型。")
        main.Add(self.test_status, 0, wx.EXPAND | wx.BOTTOM, 6)
        self.level_label = wx.StaticText(page, label="当前输入电平：尚未采集")
        main.Add(self.level_label, 0, wx.EXPAND | wx.BOTTOM, 8)

        self.test_btn = wx.Button(page, label="开始采集并识别(&T)")
        self.test_btn.Bind(wx.EVT_BUTTON, self._on_toggle_test)
        main.Add(self.test_btn, 0, wx.BOTTOM, 10)

        lbl_res = wx.StaticText(page, label="话筒采集与识别预检结果(&R)：")
        main.Add(lbl_res, 0, wx.BOTTOM, 4)
        self.test_result = wx.TextCtrl(
            page,
            style=wx.TE_MULTILINE | wx.TE_READONLY | wx.TE_DONTWRAP | wx.HSCROLL,
            size=(-1, 260),
        )
        self.test_result.SetName("话筒采集与识别预检结果")
        main.Add(self.test_result, 1, wx.EXPAND)

        helper.addItem(main, proportion=1, flag=wx.EXPAND)
        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(helper.sizer, 1, wx.EXPAND | wx.ALL, 12)
        page.SetSizer(outer)
        self.notebook.AddPage(page, "话筒与识别预检")

    def _on_toggle_test(self, _event) -> None:
        if self._testing:
            self.test_btn.Enable(False)
            self._ctrl.stop_input_test()
        else:
            self._testing = True
            self.test_btn.SetLabel("停止采集并识别(&T)")
            self.test_result.SetValue("正在启动预检采集…")
            self._ctrl.start_input_test()

    def show_test_stage(self, stage: str, message: str) -> None:
        if self._closed:
            return
        self.test_status.SetLabel(message)
        if stage == "recognizing":
            self.test_btn.Enable(False)

    def show_level(self, rms: float, peak: float) -> None:
        if not self._closed:
            self.level_label.SetLabel(f"当前输入电平：RMS {rms:.4f}，峰值 {peak:.4f}")

    def show_test_result(self, event: dict) -> None:
        if self._closed:
            return
        self._testing = False
        self.test_btn.SetLabel("开始采集并识别(&T)")
        self.test_btn.Enable(True)
        lines = [
            f"结果：{event.get('message', '')}",
            f"平均音量 RMS：{event.get('rms', 0.0):.4f}，峰值：{event.get('peak', 0.0):.4f}",
            f"识别文本：{event.get('text', '') or '（空）'}",
            f"检测语言：{event.get('language', 'unknown')}",
        ]
        self.test_result.SetValue("\n".join(lines))
