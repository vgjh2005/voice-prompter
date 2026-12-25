"""多语种切换状态与可自定义直播免手语音命令解析器。

设计原则：
1. 去掉自动语言锁定检测：自动模式始终保持 auto，不中途自动锁定打断双语/多语种切换；手动选择后才指定语言；
2. 支持用户自定义每条语音命令的多个触发关键字、全局防误触唤醒前缀与总开关，适配直播快节奏场景；
3. 自动兼容用户通过 LanguagePackRegistry 新增的任意扩展语言（“切换到 X 语”）。
"""
from __future__ import annotations

import re

from ..config import DEFAULT_VOICE_COMMANDS
from .document import normalize_text
from .language_packs import get_registry

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
_PICK_CANDIDATE = re.compile(r"^(?:选|选择)?第?([一二两三四五1-5])(?:个|首)?$")

# 支持用语音指定搜歌来源（如“用QQ音乐搜索歌曲稻香”、“网易云搜歌后来”、“搜索歌曲酷狗稻香”）
_LYRICS_SOURCE_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("qqmusic", ("qq音乐", "qq", "扣扣音乐", "腾讯音乐")),
    ("netease", ("网易云音乐", "网易云", "云音乐")),
    ("kugou", ("酷狗音乐", "酷狗")),
    ("kuwo", ("酷我音乐", "酷我")),
    ("migu", ("咪咕音乐", "咪咕")),
)


def _extract_source_and_search_query(
    norm: str,
    search_phrases: list[str],
    prefix_norm: str,
) -> tuple[str | None, str]:
    """解析带可选来源前缀/中缀的搜歌语音命令，返回 (source_key_or_None, query)。"""
    # 1. 先检查“用/在/从 + 来源 + 搜歌动词 + 查询词”，例如“用qq音乐搜索歌曲稻香”或“qq音乐搜歌稻香”
    for lead in ("用", "在", "从", ""):
        for src_key, aliases in _LYRICS_SOURCE_ALIASES:
            for alias in aliases:
                for phrase in search_phrases:
                    p_norm = normalize_text(phrase)
                    if not p_norm:
                        continue
                    combined = f"{lead}{alias}{p_norm}"
                    query = _match_search_prefix(norm, combined, prefix_norm)
                    if query:
                        return src_key, query

    # 2. 再检查常规“搜歌动词 + [用/在/从 + 来源] + 查询词”，例如“搜索歌曲用qq音乐稻香”或“搜索歌曲稻香”
    for phrase in search_phrases:
        p_norm = normalize_text(phrase)
        query = _match_search_prefix(norm, p_norm, prefix_norm)
        if not query:
            continue
        for lead in ("用", "在", "从", ""):
            for src_key, aliases in _LYRICS_SOURCE_ALIASES:
                for alias in aliases:
                    tag = f"{lead}{alias}"
                    if query.startswith(tag) and len(query) > len(tag):
                        return src_key, query[len(tag):].strip()
        return None, query

    return None, ""


class LanguageTracker:
    """简洁的语言模式容器（已移除自动语言锁定检测：自动模式始终保持 auto，仅手动切换才固定语种）。"""

    def __init__(self, initial_mode: str = "auto", registry=None):
        self._registry = registry
        self.mode = "auto"
        self.language = "zh"
        self.locked = False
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

    def set_auto(self) -> None:
        self.mode = "auto"
        self.locked = False

    def observe(self, detected: str) -> bool:
        """已移除自动锁定语言检测：始终返回 False，不再自动锁定语种。"""
        _ = detected
        return False

    def status(self) -> str:
        if self.mode == "auto":
            return "自动识别"
        return self._reg().display_name(self.language)


_COMMAND_HOMOPHONES = (
    ("题词", "提词"),
    ("体词", "提词"),
    ("替词", "提词"),
    ("梯词", "提词"),
    ("提示", "提词"),
)


def _canonicalize_command_text(norm: str) -> str:
    """将常见轻量 ASR 同音错字归一化（仅用于完整指令短语精确匹配，不影响歌词正文）。"""
    out = norm
    for src, dst in _COMMAND_HOMOPHONES:
        if src in out:
            out = out.replace(src, dst)
    return out


def _match_command_phrase(norm: str, phrase_norm: str, prefix_norm: str) -> bool:
    if not phrase_norm:
        return False
    target = f"{prefix_norm}{phrase_norm}" if prefix_norm else phrase_norm
    if norm == target:
        return True
    canon_norm = _canonicalize_command_text(norm)
    canon_target = _canonicalize_command_text(target)
    if canon_norm == canon_target:
        return True
    # 如果用户设置了专属防误触前缀（如“小提”），允许在句尾连读说出“...小提下一句”也能立即触发
    if prefix_norm and len(target) >= 3 and (norm.endswith(target) or canon_norm.endswith(canon_target)):
        return True
    return False


def _match_search_prefix(norm: str, phrase_norm: str, prefix_norm: str) -> str:
    if not phrase_norm:
        return ""
    target = f"{prefix_norm}{phrase_norm}" if prefix_norm else phrase_norm
    if norm.startswith(target):
        return norm[len(target):].strip()
    canon_norm = _canonicalize_command_text(norm)
    canon_target = _canonicalize_command_text(target)
    if canon_norm.startswith(canon_target):
        return canon_norm[len(canon_target):].strip()
    if prefix_norm and len(target) >= 3:
        pos = norm.find(target)
        if pos >= 0:
            return norm[pos + len(target):].strip()
        pos = canon_norm.find(canon_target)
        if pos >= 0:
            return canon_norm[pos + len(canon_target):].strip()
    return ""


def parse_voice_command(
    text: str,
    *,
    following: bool = False,
    has_candidates: bool = False,
    registry=None,
    commands: dict[str, list[str]] | None = None,
    prefix: str = "",
    enabled: bool = True,
    allow_while_following: bool = True,
) -> tuple[str, str] | None:
    """解析语音命令，返回 (category, value) 或 None。

    支持：
    - 候选选歌（第 1~5 个 / 取消）；
    - 自定义关键字触发：上一句、下一句、再读一遍、从头开始、搜索歌曲（前缀+歌名/歌词）、
      哼唱识别、切换到国语/粤语/自动/任意扩展语言、暂停/继续/停止/提前听下一句/切换模式；
    - 可选全局防误触前缀（如“小提”）：填写后必须念“前缀+关键字”才执行。
    """
    norm = normalize_text(text)
    if not norm:
        return None

    # 候选歌单确认在选歌期间始终优先有效
    if has_candidates and len(norm) <= 12:
        if norm in {"取消", "算了", "不用了", "退出选歌"}:
            return ("pick_candidate", "cancel")
        pick = _PICK_CANDIDATE.match(norm)
        if pick:
            number = _CN_NUM.get(pick.group(1))
            if number is not None:
                return ("pick_candidate", str(number))

    if not enabled:
        return None
    if following and not allow_while_following:
        return None

    prefix_norm = normalize_text(prefix)
    reg = registry if registry is not None else get_registry()
    cmd_map: dict[str, list[str]] = {k: list(v) for k, v in DEFAULT_VOICE_COMMANDS.items()}
    for pack in reg.custom_packs():
        key = f"lang_{pack.code}"
        if pack.switch_commands:
            cmd_map[key] = list(pack.switch_commands)
        else:
            cmd_map[key] = [f"切换到{pack.display_name}", f"切换{pack.display_name}"]
    if commands is not None:
        for k, v in commands.items():
            cmd_map[k] = list(v or [])

    # 1. 搜索歌曲前缀命令（支持指定来源如“用QQ音乐搜歌稻香”，允许最多 36 字符）
    if len(norm) <= 36:
        src_key, query = _extract_source_and_search_query(norm, cmd_map.get("search_song", ()), prefix_norm)
        if query:
            # 若跟随中且用户未设前缀，要求查询词 >= 2 字以防误触；其余情况 >= 1 字即可
            min_q = 2 if (following and not prefix_norm) else 1
            if len(query) >= min_q:
                if src_key:
                    return ("search_query_source", f"{src_key}|{query}")
                return ("search_query", query)

    if len(norm) > 22:
        return None

    # 2. 语言切换命令（国语 / 粤语 / 自动 / 任意扩展语言 X）
    for key, phrases in cmd_map.items():
        if not key.startswith("lang_"):
            continue
        lang_code = key[5:]
        for phrase in phrases:
            if _match_command_phrase(norm, normalize_text(phrase), prefix_norm):
                return ("language", lang_code)

    # 兼容状态查询
    if not prefix_norm and norm in {"当前语言", "现在是什么语言", "语言状态"}:
        return ("language", "status")

    # 3. 核心控制与播放器语音命令
    control_keys = (
        "prev_sentence",
        "next_sentence",
        "repeat_current",
        "restart_document",
        "sing_search",
        "play_pause",
        "play_resume",
        "play_stop",
        "play_prev",
        "play_next",
        "play_rewind",
        "play_forward",
        "pause",
        "resume",
        "stop",
        "cycle_mode",
    )
    for ctrl_key in control_keys:
        for phrase in cmd_map.get(ctrl_key, ()):
            if _match_command_phrase(norm, normalize_text(phrase), prefix_norm):
                return ("control", ctrl_key)

    return None
