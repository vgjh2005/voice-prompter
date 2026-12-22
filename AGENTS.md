# AGENTS.md — Voice Prompter 2.0 工程与协作纪律

所有在此仓库工作的人类开发者与 AI Agent 必须严格遵守以下纪律，避免引入回归问题或干扰用户日常环境。

## 1. NVDA 进程、测试与安装红线
- **严禁自动重启或终止用户正在运行的安装版 NVDA**：终端命令退出时 Windows Job Object 会连带杀死由命令派生的 `nvda.exe`（包括 `Start-Process nvda.exe -r` 与同进程 `Shell.Application.ShellExecute`），会导致用户失去读屏。
- **正式安装流程**：仅将构建好的文件同步至 `%APPDATA%\nvda\addons\voicePrompter` 并清理 `__pycache__`，随后明确通知用户自行重启 NVDA 即可。
- **隔离测试**：任何需要真实 NVDA 环境的验证必须使用项目根目录下的便携测试副本 `.nvda/`（已在 `.gitignore` 中忽略），严禁操作用户日常使用的安装版 NVDA，严禁修改任何历史旧版参考目录。

## 2. 代理流量节约与离线闭环测试纪律
- **禁止在测试中消耗代理流量下载大文件**：所有下载器、断点续传、SHA-256 校验、PEP 503 索引解析、模型导入与运行库安装测试，必须使用本地 `127.0.0.1` HTTP Range 服务器在离线闭环内完成。
- **默认优先国内免代理直连（`cn_direct`）**：独立 Python（华为云 / npmmirror）、PyPI（清华源）、PyTorch CUDA wheel（南大 / 阿里云）及模型仓库（ModelScope / HF-Mirror）在 `cn_direct` 模式下必须使用 `ProxyHandler({})` 并清空代理环境变量直连，减少用户代理流量开销。

## 3. 运行环境严格隔离与 Windows 并发防死锁红线
- **指定目录严格隔离**：当 `recognizerRuntimeDirectory` 非空时，`resolve_runtime()` 只允许在该目录内查找 Python/Sidecar，严禁回退借用系统 `PATH`、Miniconda 或其他目录的 Python；目录为空时通过 `bootstrap_standalone_python()` 从零搭建官方独立 Python 3.13 + `pip`。
- **0 依赖启动与 `numpy` 预热**：`sidecar/main.py` 顶层只允许导入 Python 标准库（确保 0 依赖裸环境可启动）；但在进入多线程服务前及每次 `import torch` 前必须执行可选的 `try: import numpy; except ImportError: pass`，防止 Windows 下后台线程由 `torch._C` 嵌套加载 `numpy._core._multiarray_umath` 引发 DLL 死锁。
- **子进程必须传 `stdin=subprocess.DEVNULL`**：Sidecar 主线程阻塞读取 `stdin` JSON-RPC 管道，所有 `subprocess.Popen` / `subprocess.run`（`pip`、`runtime-info`、`smtc` 等）必须传入 `stdin=subprocess.DEVNULL` 且开启 `-u` / `PYTHONUNBUFFERED=1`，否则会触发 Windows 同步匿名管道内核死锁。
- **清空运行环境安全护栏**：清空运行环境目录必须经过 `check_wipe_safety()`（拒绝盘符根目录、系统目录、用户主目录及 Conda/系统公共 Python 目录），并先停止 Sidecar 释放文件句柄后再将目录还原为空文件夹。

## 4. NVDA 退出安全与无障碍 UI 规范
- **退出安全**：`terminate()` 与 `menu.detach()` 严禁对 NVDA 系统托盘菜单调用 `Remove` / `Destroy`（防止 NVDA 退出时触发 `0xc0000374` 堆损坏）。
- **非模态对话框关闭**：全部非模态对话框 `_on_close` 必须直接调用 `self.Destroy()`，禁止使用 `wx.ID_CANCEL` / `wx.ID_CLOSE`（会触发 `OnCloseWindow` 循环）。
- **100% 控件可读性**：
  - 禁止使用 `wx.SpinCtrlDouble`，改用 `gui.nvdaControls.SelectOnFocusSpinCtrl` 或 `wx.Choice`；
  - 多选列表禁止使用原生 `wx.CheckListBox`（Windows 自绘不暴露选中状态），必须使用 NVDA 官方 `gui.nvdaControls.CustomCheckListBox`，且在 `EVT_CHECKLISTBOX` 回调中显式调用 `event.Skip()` 保留 `EVENT_OBJECT_STATECHANGE` 通知；
  - 所有多行只读 `wx.TextCtrl` 必须采用“标签在上 + 全宽 `wx.EXPAND` + `wx.TE_DONTWRAP | wx.HSCROLL` + `SetName()`”，防止窄栏短换行影响读屏逐行阅读。
- **语音宿主与显存**：独立语音宿主采用 `--onedir` 共享池并异步预热；8GB 显存 GPU 上 Qwen3-ASR 统一使用 `torch.float16` 并通过 `self._asr_lock` 串行加载，避免 `meta tensor` 与 OOM 崩溃。

## 5. 交付、测试与开源仓库规范
- 每次改动交付前必须通过：
  ```powershell
  python -m compileall -q addon sidecar voiceHost tests
  python tests/selfcheck.py
  ```
  全部测试通过后再执行单次 `python build.py --skip-selfcheck`。
- 仓库遵循 **GNU GPL-2.0** 协议（兼容 NVDA 官方附加组件商店）；严禁向 Git 提交 `.nvda/`、`.build/`、`.build_runtime/`、`.models/`、`dist/`、模型权重、密钥或个人本机绝对路径，`.nvda-addon` 安装包仅通过 GitHub Releases 发布。
