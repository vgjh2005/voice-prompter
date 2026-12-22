"""字面 + 普通话拼音/粤语近音混合字符相似度引擎（纯 Python，零第三方依赖）。

解决传统字面匹配的最大痛点：ASR 识别错字 80% 以上是同音字或近音字
（例如“现场/线场”“以后/已后”“爱你/碍你”“真/珍”“念/恋”）。
"""
from __future__ import annotations

from functools import lru_cache

from .phonetics_data import char_pinyin

# 常见平翘舌、前后鼻音、边鼻音、唇齿/舌根模糊声母归类。
_INITIALS = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w",
)

_FUZZY_INITIAL_MAP = {
    "zh": "z", "ch": "c", "sh": "s",
    "l": "n", "r": "n",
    "h": "f",
}

_FUZZY_FINAL_MAP = {
    "ang": "an", "eng": "en", "ing": "in",
    "iang": "ian", "uang": "uan",
    "iong": "ong",
    "ve": "ue", "v": "u",
}

# 粤语常见高频同音/近音字簇（补充普通话拼音无法覆盖的粤语读音等价关系）。
_CANTONESE_EQUIV_GROUPS = (
    "系喺係", "唔吾吴伍五", "嘅既记寄纪", "咗左阻祖组", "啲的滴迪",
    "佢渠巨距句", "冇无某毛冒", "嚟来黎离梨", "喺系海害", "咩乜乜",
    "点典店垫", "边编变便", "讲港钢降", "睇体替梯", "返翻反范",
    "听厅廷停", "话画华化", "知枝之芝", "爱碍哀埃", "心深森身申",
    "人仁忍银", "情晴程城成", "梦蒙萌", "风丰峰封疯", "雨宇羽与语",
    "夜野爷也", "星升声胜", "月越粤悦", "光广港", "天田甜添",
    "地弟第递", "你呢尼泥", "我饿鹅俄", "他她它拖", "一乙逸日",
    "不笔毕", "在再载宰", "有友又右诱", "到道倒岛盗", "好号浩豪",
    "想相香箱乡", "唱畅厂长场", "歌哥高稿", "词辞慈瓷", "忘望亡旺",
)

_YUE_GROUP_ID: dict[str, int] = {}
for _gid, _group in enumerate(_CANTONESE_EQUIV_GROUPS):
    for _ch in _group:
        _YUE_GROUP_ID[_ch] = _gid


@lru_cache(maxsize=8192)
def split_pinyin(py: str) -> tuple[str, str]:
    if not py:
        return "", ""
    for initial in _INITIALS:
        if py.startswith(initial):
            return initial, py[len(initial):]
    return "", py


@lru_cache(maxsize=8192)
def fuzzy_pinyin(py: str) -> tuple[str, str]:
    ini, fin = split_pinyin(py)
    return _FUZZY_INITIAL_MAP.get(ini, ini), _FUZZY_FINAL_MAP.get(fin, fin)


@lru_cache(maxsize=32768)
def char_match_score(expected: str, actual: str, language: str = "zh", phonetic: bool = True) -> float:
    """计算单字符在 Smith-Waterman 里的替换得分（范围 [-1.0, 2.0]）。

    - 完全同字：+2.0
    - 同音字（拼音完全相同，或粤语高频同音字簇命中）：+1.75
    - 模糊近音（平翘舌/前后鼻音/n-l/f-h）：+1.35
    - 同韵母不同声母（唱歌押韵容错，仅轻度加分，防止误匹配）：+0.35
    - 不相关字符：-1.0
    """
    if expected == actual:
        return 2.0
    if not phonetic:
        return -1.0
    # 拉丁字母/数字不区分大小写
    if expected.isascii() and actual.isascii():
        return 2.0 if expected.lower() == actual.lower() else -1.0
    if language == "yue":
        g1 = _YUE_GROUP_ID.get(expected)
        if g1 is not None and g1 == _YUE_GROUP_ID.get(actual):
            return 1.75
    p1 = char_pinyin(expected)
    p2 = char_pinyin(actual)
    if not p1 or not p2:
        return -1.0
    if p1 == p2:
        return 1.75
    f1 = fuzzy_pinyin(p1)
    f2 = fuzzy_pinyin(p2)
    if f1 == f2:
        return 1.35
    # 同一声母且韵母前缀相似（如 an/ai、ou/uo）或相同核心韵母（唱歌押韵近音）
    if f1[1] and f1[1] == f2[1] and len(f1[1]) >= 2:
        return 0.35
    if f1[0] and f1[0] == f2[0] and f1[1] and f2[1] and f1[1][0] == f2[1][0]:
        return 0.45
    return -1.0


def text_to_pinyin_key(text: str) -> str:
    """将中文字符串转为模糊拼音索引串，供本地曲库同音搜歌使用。"""
    parts = []
    for ch in text:
        if ch.isascii() and ch.isalnum():
            parts.append(ch.lower())
        else:
            py = char_pinyin(ch)
            if py:
                ini, fin = fuzzy_pinyin(py)
                parts.append(ini + fin)
    return " ".join(parts)
