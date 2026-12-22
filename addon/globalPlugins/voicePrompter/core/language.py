"""多语种与可扩展语言包自动识别投票锁、免手操作语音指令解析器。

设计原则：
1. 默认内置普通话（zh）与粤语（yue），两者默认均允许混读/混唱英语（遇到英文片段不破坏原有语言锁）；
2. 自动兼容用户通过 LanguagePackRegistry 新增的任意扩展语言及其自定义语音切换指令；
3. 跟随中只响应带明确前缀的控制短指令，避免误把正文歌词当指令。
"""
from __future__ import annotations

import re

from .document import normalize_text
from .language_packs import get_registry

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}

_BASE_LANG_COMMANDS = {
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
    """自动语言投票与手动锁（支持内置普通话/粤语及任意用户扩展语言，国语/粤语默认容忍英语混入）。"""

    def __init__(self, initial_mode: str = "auto", registry=None):
        self._registry = registry
        self.mode = "auto"
        self.language = "zh"
        self.locked = False
        self._votes: list[str] = []
        if initial_mode and initial_mode != "auto":
            self.set_manual(initial_mode)

    def _reg(self):
        return self._registry if self._registry is not None else get_registry()

    def _valid_codes(self) -> set[str]:
        return set(self._reg().sidecar_profiles().keys())

    def set_manual(self, language: str) -> None:
        code = (language or "zh").strip().lower()
        if code not in self._valid_codes():
            code = "zh"
        self.mode = code
        self.language = code
        self.locked = True
        self._votes.clear()

    def set_auto(self) -> None:
        self.mode = "auto"
        self.locked = False
        self._votes.clear()

    def observe(self, detected: str) -> bool:
        """连续两票（或三票中两票）一致即锁定语言；返回是否刚刚发生锁定。

        关键保护：当系统仅启用默认普通话/粤语（未安装独立 `en` 扩展包）时，
        检测到 `"en"` 视为国语/粤语允许的混英片段，不触发语言切换或污染投票！
        """
        code = (detected or "").strip().lower()
        if self.locked or not code or code == "unknown":
            return False
        valid = self._valid_codes()
        if code not in valid:
            return False
        # 如果用户当前没有专门安装英语包，或刚刚在国语/粤语中混入一句英文，跳过英语投票避免打断中粤锁定
        if code == "en" and "en" not in valid:
            return False
        self._votes.append(code)
        if len(self._votes) > 3:
            self._votes = self._votes[-3:]
        if self._votes.count(code) >= 2:
            self.language = code
            self.locked = True
            return True
        return False

    def status(self) -> str:
        name = self._reg().display_name(self.language)
        if self.mode == "auto":
            return f"自动识别（已锁定{name}）" if self.locked else f"自动识别（当前倾向{name}）"
        return f"手动{name}"


def parse_voice_command(
    text: str,
    *,
    following: bool = False,
    has_candidates: bool = False,
    registry=None,
) -> tuple[str, str] | None:
    """解析语音指令，返回 (category, value) 或 None。"""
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

    for lang_val, phrases in _BASE_LANG_COMMANDS.items():
        if norm in phrases:
            return ("language", lang_val)

    reg = registry if registry is not None else get_registry()
    for pack in reg.custom_packs():
        for phrase in pack.switch_commands:
            if norm == normalize_text(phrase):
                return ("language", pack.code)

    for ctrl_val, phrases in _HANDSFREE_COMMANDS.items():
        if norm in phrases:
            return ("control", ctrl_val)

    if not following:
        match = _SEARCH_PREFIX.match(norm)
        if match and len(match.group(1)) >= 2:
            return ("search_query", match.group(1))
    return None
