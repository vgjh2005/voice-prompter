"""字面 + 普通话拼音 / 粤语近音 / 混英音近 / 日韩假名谚文 / 自定义语言包配套文件混合相似度引擎。

解决传统字面匹配的最大痛点：
1. 中文同音/近音容错（普通话拼音 + 粤语高频同音字簇）；
2. 国语/粤语默认允许混英语：对嵌入的英文单词提供唱歌弱读/清浊辅音近音容错；
3. 日文片假名↔平假名折叠、韩文谚文初/中/终声母近音拆解；
4. 无缝融合用户扩展语言包配套文件（homophones.txt 同音字词组 + phonetic_map.tsv 音素映射表）。
"""
from __future__ import annotations

from functools import lru_cache

from .document import fold_katakana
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

# 英语唱歌常见清浊辅音/近音字母对与元音簇（供国语/粤语混英及纯英语容错）。
_EN_VOWELS = frozenset("aeiouy")
_EN_CONSONANT_GROUPS = (
    frozenset("pb"),
    frozenset("td"),
    frozenset("kgcq"),
    frozenset("fv"),
    frozenset("szcx"),
    frozenset("mn"),
    frozenset("lr"),
    frozenset("wv"),
    frozenset("jg"),
)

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

# 按语言代码缓存用户自定义语言包配套文件的单字等价组、词组规整表与自定义音素映射表
_CUSTOM_CHAR_GROUPS: dict[str, dict[str, set[int]]] = {}
_CUSTOM_WORD_CANON: dict[str, dict[str, str]] = {}
_CUSTOM_PHONETIC_MAP: dict[str, dict[str, str]] = {}
_CUSTOM_ALLOW_EN: dict[str, bool] = {"zh": True, "yue": True}
_CUSTOM_FOLD_KANA: dict[str, bool] = {}


def sync_custom_language_packs(packs: dict) -> None:
    """将 LanguagePackRegistry 加载的配套同音表与音素映射同步到匹配引擎并清空评分缓存。"""
    _CUSTOM_CHAR_GROUPS.clear()
    _CUSTOM_WORD_CANON.clear()
    _CUSTOM_PHONETIC_MAP.clear()
    _CUSTOM_ALLOW_EN.clear()
    _CUSTOM_FOLD_KANA.clear()
    _CUSTOM_ALLOW_EN["zh"] = True
    _CUSTOM_ALLOW_EN["yue"] = True

    for code, pack in (packs or {}).items():
        _CUSTOM_ALLOW_EN[code] = bool(getattr(pack, "allow_english_mixing", True))
        _CUSTOM_FOLD_KANA[code] = bool(getattr(pack, "fold_katakana", False))
        char_groups: dict[str, set[int]] = {}
        word_canon: dict[str, str] = {}
        for gid, grp in enumerate(getattr(pack, "equiv_groups", ()) or ()):
            if not grp:
                continue
            canon = grp[0]
            for item in grp:
                if len(item) == 1:
                    char_groups.setdefault(item, set()).add(gid)
                elif len(item) >= 2:
                    word_canon[item] = canon
        if char_groups:
            _CUSTOM_CHAR_GROUPS[code] = char_groups
        if word_canon:
            _CUSTOM_WORD_CANON[code] = word_canon
        pmap = dict(getattr(pack, "phonetic_map", {}) or {})
        if pmap:
            _CUSTOM_PHONETIC_MAP[code] = pmap

    char_match_score.cache_clear()


def canonicalize_for_language(text: str, language: str = "zh") -> str:
    """应用自定义语言包的多字词同音规整（如英语 luv->love、gonna->going）与日文片假名折叠。"""
    if not text:
        return ""
    out = fold_katakana(text) if _CUSTOM_FOLD_KANA.get(language, False) else text
    word_map = _CUSTOM_WORD_CANON.get(language)
    if word_map:
        for variant, canon in word_map.items():
            if variant != canon and variant in out:
                out = out.replace(variant, canon)
    return out


def _hangul_decompose(ch: str) -> tuple[int, int, int] | None:
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        s = code - 0xAC00
        return s // 588, (s % 588) // 28, s % 28
    return None


def _ascii_phonetic_score(a: str, b: str, allow_english: bool) -> float:
    al, bl = a.lower(), b.lower()
    if al == bl:
        return 2.0
    if not allow_english or not (al.isalpha() and bl.isalpha()):
        return -1.0
    if al in _EN_VOWELS and bl in _EN_VOWELS:
        return 0.65
    for grp in _EN_CONSONANT_GROUPS:
        if al in grp and bl in grp:
            return 1.25
    return -1.0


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

    - 完全同字（含片假名↔平假名折叠）：+2.0
    - 同音字（普通话拼音、粤语同音字簇、自定义语言包配套 homophones / phonetic_map）：+1.75
    - 模糊近音（平翘舌/前后鼻音/n-l/f-h、韩文谚文同初+中声、混英清浊辅音近音）：+1.25 ~ +1.55
    - 轻度近音（同韵母/英语元音弱化/韩文同韵）：+0.35 ~ +0.70
    - 不相关字符：-1.0
    """
    if expected == actual:
        return 2.0
    if not phonetic:
        return -1.0

    # 1. 拉丁字母/数字（国语/粤语默认开启 allow_english_mixing，支持混英近音容错）
    if expected.isascii() and actual.isascii():
        allow_en = _CUSTOM_ALLOW_EN.get(language, True)
        return _ascii_phonetic_score(expected, actual, allow_en)

    # 2. 日文片假名↔平假名自动等价
    fk1, fk2 = fold_katakana(expected), fold_katakana(actual)
    if fk1 == fk2:
        return 2.0

    # 3. 自定义语言包配套文件：同音字组（homophones.txt）与音素映射表（phonetic_map.tsv）
    cg = _CUSTOM_CHAR_GROUPS.get(language)
    if cg:
        g1 = cg.get(fk1.lower()) or cg.get(expected.lower())
        g2 = cg.get(fk2.lower()) or cg.get(actual.lower())
        if g1 and g2 and (g1 & g2):
            return 1.75

    cpm = _CUSTOM_PHONETIC_MAP.get(language)
    if cpm:
        cp1 = cpm.get(fk1.lower()) or cpm.get(expected.lower())
        cp2 = cpm.get(fk2.lower()) or cpm.get(actual.lower())
        if cp1 and cp2:
            if cp1 == cp2:
                return 1.75
            if len(cp1) >= 2 and len(cp2) >= 2 and (cp1[:2] == cp2[:2] or cp1[-2:] == cp2[-2:]):
                return 1.05

    # 4. 韩文谚文初/中/终声母拆解容错
    h1, h2 = _hangul_decompose(expected), _hangul_decompose(actual)
    if h1 is not None and h2 is not None:
        if h1[0] == h2[0] and h1[1] == h2[1]:
            return 1.55
        if h1[1] == h2[1]:
            return 0.65
        return -1.0

    # 5. 内置粤语高频同音字簇
    if language == "yue":
        g1 = _YUE_GROUP_ID.get(expected)
        if g1 is not None and g1 == _YUE_GROUP_ID.get(actual):
            return 1.75

    # 6. 普通话拼音及方言近音兜底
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
    if f1[1] and f1[1] == f2[1] and len(f1[1]) >= 2:
        return 0.35
    if f1[0] and f1[0] == f2[0] and f1[1] and f2[1] and f1[1][0] == f2[1][0]:
        return 0.45
    return -1.0


def text_to_pinyin_key(text: str, language: str = "zh") -> str:
    """将文本转为模糊音素索引串（支持汉字拼音、英文单词、日韩假名与自定义音素表），供本地曲库同音搜歌使用。"""
    cpm = _CUSTOM_PHONETIC_MAP.get(language) or {}
    parts = []
    buf_ascii = []

    def flush_ascii():
        if buf_ascii:
            parts.append("".join(buf_ascii))
            buf_ascii.clear()

    for ch in text:
        if ch.isascii() and ch.isalnum():
            buf_ascii.append(ch.lower())
            continue
        flush_ascii()
        fk = fold_katakana(ch)
        if fk.lower() in cpm:
            parts.append(cpm[fk.lower()])
            continue
        py = char_pinyin(ch)
        if py:
            ini, fin = fuzzy_pinyin(py)
            parts.append(ini + fin)
        elif not ch.isspace() and ("\u3040" <= fk <= "\u30ff" or "\uac00" <= ch <= "\ud7af"):
            parts.append(fk)
    flush_ascii()
    return " ".join(parts)
