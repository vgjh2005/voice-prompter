"""Voice Prompter 2.0 NVDA 全局插件入口与可重映射输入手势。"""
from __future__ import annotations

try:
    import globalPluginHandler
    import scriptHandler
except ImportError:
    globalPluginHandler = None
    scriptHandler = None

if globalPluginHandler is not None:
    from .app.controller import PrompterController

    CATEGORY = "Voice Prompter"

    def script(description: str):
        return scriptHandler.script(description=description, category=CATEGORY)

    class GlobalPlugin(globalPluginHandler.GlobalPlugin):
        def __init__(self):
            super().__init__()
            self.controller = PrompterController(self)

        def terminate(self):
            if getattr(self, "controller", None):
                self.controller.terminate()
                self.controller = None
            super().terminate()

        def getScript(self, gesture):
            ctrl = getattr(self, "controller", None)
            if ctrl:
                if ctrl.command_layer_active:
                    return ctrl.command_layer_script(gesture)
                # 听唱搜歌或刚搜出候选歌单时，直接响应 F / 1~5 / Escape，免去先按命令层前缀！
                quick = ctrl.quick_sing_or_pick_script(gesture)
                if quick is not None:
                    return quick
            return super().getScript(gesture)

        @script("进入一次性提词命令层；问号听帮助，Escape 退出")
        def script_commandLayer(self, gesture):
            self.controller.activate_command_layer()

        @script("开始或停止自动跟随")
        def script_startStop(self, gesture):
            self.controller.toggle_follow()

        @script("暂停或恢复自动跟随")
        def script_pauseResume(self, gesture):
            self.controller.toggle_pause()

        @script("唱一句自动找歌词并缓存到本地")
        def script_singSearch(self, gesture):
            self.controller.toggle_sing_search()

        @script("打开搜歌与本地歌词库")
        def script_songSearchDialog(self, gesture):
            self.controller.open_song_search()

        @script("下一句")
        def script_nextSentence(self, gesture):
            self.controller.next_sentence()

        @script("上一句")
        def script_previousSentence(self, gesture):
            self.controller.previous_sentence()

        @script("重报当前句")
        def script_repeatCurrent(self, gesture):
            self.controller.repeat_current()

        @script("重报下一句")
        def script_repeatNext(self, gesture):
            self.controller.repeat_next()

        @script("循环切换演讲、弹唱与清唱、伴奏同步模式")
        def script_cycleMode(self, gesture):
            self.controller.cycle_mode()

        @script("循环切换提词声道（双耳 / 仅左耳 / 仅右耳）")
        def script_cycleEarChannel(self, gesture):
            self.controller.cycle_ear_channel()

        @script("强制普通话")
        def script_forceMandarin(self, gesture):
            self.controller.set_language("zh")

        @script("强制粤语")
        def script_forceCantonese(self, gesture):
            self.controller.set_language("yue")

        @script("恢复自动识别语言")
        def script_autoLanguage(self, gesture):
            self.controller.set_language("auto")

        @script("开启或关闭剪贴板监视")
        def script_toggleClipboard(self, gesture):
            self.controller.toggle_clipboard()

        @script("立即捕获剪贴板文稿")
        def script_captureClipboard(self, gesture):
            self.controller.capture_clipboard()

        @script("输入句子编号并跳转")
        def script_sentenceJump(self, gesture):
            self.controller.activate_sentence_jump()

        @script("朗读当前句子编号")
        def script_reportSentenceNumber(self, gesture):
            self.controller.report_sentence_number()

        @script("报告 Voice Prompter 2 当前状态")
        def script_reportStatus(self, gesture):
            self.controller.report_status()

        @script("打开 TXT 或 LRC 文稿")
        def script_openDocument(self, gesture):
            self.controller.open_document()

        @script("打开 Voice Prompter 2 设置")
        def script_openSettings(self, gesture):
            self.controller.open_settings()

        @script("打开语音识别与模型管理")
        def script_recognitionCenter(self, gesture):
            self.controller.open_recognition_center()

        __gestures = {
            "kb:NVDA+alt+p": "commandLayer",
            "kb:NVDA+alt+v": "commandLayer",
        }
