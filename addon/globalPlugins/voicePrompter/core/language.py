"""普通话/粤语自动识别投票锁与免手操作语音指令解析器。

语音指令设计原则：
- 跟随中只响应带明确前缀的语言/控制短指令，避免误把正文歌词当指令；
- 候选歌单确认阶段支持语音说出“第 1 个 / 第 2 个 / 第 3 个 / 取消”，方便弹唱时双手不离乐器。
"""
from __future__ import annotations

import re

from .document import normalize_text

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}

_LANG_COMMANDS = {
    "zh": {"切换普通话", "普通话模式", "改用普通话", "用普通话", "说普通话", "强制普通话"},
    "yue": {"切换粤语", "粤语模式", "改用粤语", "用粤语", "讲粤语", "广东话模式", "切换广东话", "强制粤语"},
    "auto": {"自动语言", "恢复自动语言", "自动识别语言", "语言自动"},
    "status": {"当前语言", "现在是什么语言", "语言状态"},
}

_HANDSFREE_COMMANDS = {
    "pause": {"暂停提词", "暂停跟随", "提词暂停"},
    "resume": {"继续提词", "恢复跟随", "继续跟随"},
    "stop": {"停止提词", "停止跟随", "结束提词"},
    "search_sing": {"唱一句找歌词", "听歌找歌词", "帮我找歌词", "自动找歌词", "唱一句搜歌"},
    "repeat_current": {"重报当前句", "再念一遍"},
}

_SEARCH_PREFIX = re.compile(r"^(?:搜歌|搜索歌词|找歌词|找一下|我要唱)(.+)$")
_PICK_CANDIDATE = re.compile(r"^(?:选|选择)?第?([一二两三四五1-5])(?:个|首)?$")


class LanguageTracker:
    """自动语言投票与手动锁。"""

    def __init__(self, initial_mode: str = "auto"):
        self.mode = initial_mode if initial_mode in {"auto", "zh", "yue"} else "auto"
        self.language = "yue" if self.mode == "yue" else "zh"
        self.locked = self.mode != "auto"
        self._votes: list[str] = []

    def set_manual(self, language: str) -> None:
        self.mode = "yue" if language == "yue" else "zh"
        self.language = self.mode
        self.locked = True
        self._votes.clear()

    def set_auto(self) -> None:
        self.mode = "auto"
        self.locked = False
        self._votes.clear()

    def observe(self, detected: str) -> bool:
        """连续两票（或三票中两票）一致即锁定语言；返回是否刚刚发生锁定。"""
        if self.locked or detected not in {"zh", "yue"}:
            return False
        self._votes.append(detected)
        if len(self._votes) > 3:
            self._votes = self._votes[-3:]
        if self._votes.count(detected) >= 2:
            self.language = detected
            self.locked = True
            return True
        return False

    def status(self) -> str:
        name = "粤语" if self.language == "yue" else "普通话"
        if self.mode == "auto":
            return f"自动识别（已锁定{name}）" if self.locked else f"自动识别（当前倾向{name}）"
        return f"手动{name}"


def parse_voice_command(
    text: str,
    *,
    following: bool = False,
    has_candidates: bool = False,
) -> tuple[str, str] | None:
    """解析语音指令，返回 (category, value) 或 None。

    category 取值：
    - "language": value 为 "zh" | "yue" | "auto" | "status"
    - "control": value 为 "pause" | "resume" | "stop" | "search_sing" | "repeat_current"
    - "pick_candidate": value 为 "1".."5" | "cancel"
    - "search_query": value 为歌名/歌词关键词（仅非跟随状态下识别）
    """
    norm = normalize_text(text)
    if not norm or len(norm) > 18:
        return None

    if has_candidates:
        if norm in {"取消", "算了", "不用了", "退出选歌"}:
            return ("pick_candidate", "cancel")
        pick = _PICK_CANDIDATE.match(norm)
        if pick:
            number = _CN_NUM.get(pick.group(1))
            if number is not None:
                return ("pick_candidate", str(number))

    for lang_val, phrases in _LANG_COMMANDS.items():
        if norm in phrases:
            return ("language", lang_val)

    for ctrl_val, phrases in _HANDSFREE_COMMANDS.items():
        if norm in phrases:
            return ("control", ctrl_val)

    if not following:
        match = _SEARCH_PREFIX.match(norm)
        if match and len(match.group(1)) >= 2:
            return ("search_query", match.group(1))
    return None
