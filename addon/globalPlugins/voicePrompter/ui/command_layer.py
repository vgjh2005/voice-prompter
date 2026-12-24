"""一次性 / 粘滞提词命令层、数字跳句与候选歌曲快速数字确认。"""
from __future__ import annotations

import time

from .. import settings


class CommandLayerController:
    def __init__(self, controller):
        self._ctrl = controller
        self._deadline = 0.0
        self._latched = False
        self._numeric_mode = False
        self._direct_jump = False
        self._digits = ""
        self._candidate_pick_deadline = 0.0

    @property
    def active(self) -> bool:
        return self._latched or self._deadline > time.monotonic()

    @property
    def candidate_pick_active(self) -> bool:
        return bool(self._ctrl.pending_candidates) and self._candidate_pick_deadline > time.monotonic()

    def activate_candidate_picker(self, timeout: float = 18.0) -> None:
        self._candidate_pick_deadline = time.monotonic() + float(timeout)

    def clear_candidate_picker(self) -> None:
        self._candidate_pick_deadline = 0.0

    def leave(self) -> None:
        self._deadline = 0.0
        self._latched = False
        self._numeric_mode = False
        self._direct_jump = False
        self._digits = ""
        self._candidate_pick_deadline = 0.0

    def check_timeout(self, now: float) -> bool:
        if self._candidate_pick_deadline and now >= self._candidate_pick_deadline:
            self._candidate_pick_deadline = 0.0
        if self._deadline and now >= self._deadline:
            self.leave()
            return True
        return False

    def activate(self) -> None:
        self._numeric_mode = False
        self._direct_jump = False
        self._digits = ""
        self._latched = bool(settings.get("commandLayerSticky"))
        self._deadline = 0.0 if self._latched else time.monotonic() + 10.0
        self._ctrl.announce("提词命令层。按问号听命令帮助，按 Escape 退出")

    def activate_jump(self, from_layer: bool = False) -> None:
        if not self._ctrl.document:
            self._ctrl.announce("尚未载入文稿")
            return
        self._direct_jump = not from_layer
        self._latched = bool(settings.get("commandLayerSticky")) if from_layer else False
        self._deadline = 0.0 if self._latched else time.monotonic() + 10.0
        self._numeric_mode = True
        self._digits = ""
        self._ctrl.announce(f"数字跳句。输入 1 到 {len(self._ctrl.document)} 的编号，回车确认，Escape 取消")

    def _finish_key(self) -> None:
        from_direct = self._direct_jump
        self._numeric_mode = False
        self._direct_jump = False
        self._digits = ""
        self._latched = False if from_direct else bool(settings.get("commandLayerSticky"))
        self._deadline = 0.0

    @staticmethod
    def gesture_keys(gesture) -> list[str]:
        identifiers = getattr(gesture, "normalizedIdentifiers", None) or getattr(gesture, "identifiers", None) or []
        keys = []
        for item in identifiers:
            part = str(item).split(":", 1)[-1].strip().lower()
            if part and part not in keys:
                keys.append(part)
        return keys

    def execute(self, gesture) -> None:
        keys = self.gesture_keys(gesture)
        key_set = set(keys)
        if "escape" in key_set:
            self.leave()
            if self._ctrl.pending_candidates:
                self._ctrl.cancel_song_candidates()
            else:
                self._ctrl.announce("已退出提词命令层")
            return

        help_keys = {"?", "shift+/", "/+shift", "f1"}
        digit_map = {str(n): str(n) for n in range(10)}
        digit_map.update({f"numpad{n}": str(n) for n in range(10)})

        if self._numeric_mode:
            digit = next((digit_map[k] for k in keys if k in digit_map), None)
            if digit is not None and len(self._digits) < 6:
                self._digits += digit
                if not self._latched:
                    self._deadline = time.monotonic() + 10.0
                self._ctrl.announce(self._digits)
            elif key_set & {"enter", "numpadenter"}:
                num = self._digits
                self._finish_key()
                if num:
                    self._ctrl.jump_to_sentence(int(num))
                else:
                    self._ctrl.announce("未输入句子编号")
            elif "backspace" in key_set:
                self._digits = self._digits[:-1]
                if not self._latched:
                    self._deadline = time.monotonic() + 10.0
                self._ctrl.announce(self._digits or "编号已清空")
            elif key_set & help_keys:
                self._ctrl.announce("输入句子编号，回车确认；退格删除；Escape 取消")
            else:
                self._ctrl.announce("数字跳句中，请输入数字、回车或 Escape")
            return

        # 若当前有待确认的搜歌候选，优先支持按 1~5 直接选中！
        if self._ctrl.pending_candidates:
            pick = next((digit_map[k] for k in keys if k in digit_map and digit_map[k] in "12345"), None)
            if pick is not None:
                self._finish_key()
                self._ctrl.select_song_candidate(int(pick))
                return

        if "j" in key_set:
            self.activate_jump(from_layer=True)
            return

        if key_set & help_keys:
            if not self._latched:
                self._deadline = time.monotonic() + 10.0
            custom_packs = self._ctrl.language_packs.custom_packs()[:6]
            ext_help = (
                "，" + "，".join(f"{4 + idx} {p.display_name}" for idx, p in enumerate(custom_packs))
                if custom_packs else ""
            )
            self._ctrl.announce(
                "命令层：空格开始或停止，P 暂停，N 下一句，B 上一句，C 重报当前句，X 重报下一句，Home 或 0 从头开始，"
                "J 数字跳句，R 朗读句编号，M 切换演讲/弹唱/伴奏模式，F 唱一句或哼唱找歌词，Q 打开搜歌与曲库，"
                f"左中括号提词提前半秒，右中括号提词延后半秒，1 普通话，2 粤语，3 自动语言{ext_help}，E 切换双耳或单耳提词，"
                "K 剪贴板监视，V 读剪贴板，O 打开文稿，I 捕获剪贴板，T 识别与模型中心，S 报告状态，G 设置，Escape 退出"
            )
            return

        actions = {
            "space": self._ctrl.toggle_follow,
            "p": self._ctrl.toggle_pause,
            "n": self._ctrl.next_sentence,
            "rightarrow": self._ctrl.next_sentence,
            "b": self._ctrl.previous_sentence,
            "leftarrow": self._ctrl.previous_sentence,
            "c": self._ctrl.repeat_current,
            "uparrow": self._ctrl.repeat_current,
            "x": self._ctrl.repeat_next,
            "downarrow": self._ctrl.repeat_next,
            "home": self._ctrl.restart_document,
            "0": self._ctrl.restart_document,
            "m": self._ctrl.cycle_mode,
            "f": self._ctrl.toggle_sing_search,
            "q": self._ctrl.open_song_search,
            "e": self._ctrl.cycle_ear_channel,
            "[": lambda: self._ctrl.nudge_timeline_offset(0.5),
            "]": lambda: self._ctrl.nudge_timeline_offset(-0.5),
            "1": lambda: self._ctrl.set_language("zh"),
            "2": lambda: self._ctrl.set_language("yue"),
            "3": lambda: self._ctrl.set_language("auto"),
            "k": self._ctrl.toggle_clipboard,
            "v": self._ctrl.capture_clipboard,
            "t": self._ctrl.open_recognition_center,
            "s": self._ctrl.report_status,
            "o": self._ctrl.open_document,
            "i": self._ctrl.capture_clipboard,
            "d": lambda: self._ctrl.open_recognition_center("models"),
            "g": self._ctrl.open_settings,
            "r": self._ctrl.report_sentence_number,
        }
        for idx, pack in enumerate(self._ctrl.language_packs.custom_packs()[:6]):
            actions[str(4 + idx)] = lambda code=pack.code: self._ctrl.set_language(code)
        action = next((actions[k] for k in keys if k in actions), None)
        self._finish_key()
        if action:
            action()
        else:
            self._ctrl.announce("无效命令键" + ("，仍在提词命令层" if self._latched else "，已退出提词命令层"))
