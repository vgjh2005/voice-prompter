"""可扩展语言包与配套文件（同音字表 / 音素映射表 / ASR 映射 / 独立提词语音）注册管理引擎。

设计原则：
1. 默认保持简洁的“普通话（zh）+ 粤语（yue）+ 自动识别（auto）”，且国语/粤语默认原生允许混读/混唱英语；
2. 用户可在 `<languagesDirectory>/<code>/` 下自行添加、编辑、导入、导出任意新增语言及配套文件：
   - `language.json`：语言代码、名称、脚本类型、混英开关、ASR 各引擎映射、匹配阈值、免手语音指令、独立提词音色；
   - `homophones.txt`（可选配套文件）：同音/近音等价字或词组，每行一组；
   - `phonetic_map.tsv` / `.json`（可选配套文件）：字符/词 -> 读音音素映射表，供模糊匹配与本地搜歌使用。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from ..config import DEFAULT_LANGUAGES_DIR

_CODE_RE = re.compile(r"^[a-z][a-z0-9_-]{1,23}$")
_VALID_SCRIPTS = ("cjk", "latin", "kana", "hangul", "mixed")


@dataclass
class LanguagePack:
    code: str
    display_name: str
    builtin: bool = False
    script: str = "cjk"                       # cjk / latin / kana / hangul / mixed
    allow_english_mixing: bool = True         # 国语/粤语默认允许混英语；新增语言可自由开关
    fold_katakana: bool = False               # 日文片假名 -> 平假名归一化
    asr_qwen: str | None = None               # Qwen3-ASR 官方语言名（如 "Japanese", "Sichuan"）
    asr_sensevoice: str = "auto"              # SenseVoiceSmall 语言码（zh/yue/en/ja/ko/auto）
    asr_firered: str = "auto"                 # FireRedASR 语言策略（auto/zh/unsupported）
    asr_aligner: str | None = None            # Qwen3-ForcedAligner 11 语种名（如 "Japanese"）
    detected_aliases: tuple[str, ...] = ()    # ASR 返回语言标签别名
    thresholds: dict[str, float] = field(default_factory=lambda: {"similarity": 0.56, "advance": 0.63, "recover": 0.72})
    switch_commands: tuple[str, ...] = ()
    homophones_file: str = ""
    phonetic_map_file: str = ""
    voice_identifier: str = ""
    voice_rate: int = 58
    voice_pitch: int = 50
    voice_volume: int = 100
    sample_text: str = ""
    directory: str = ""
    # 已从配套文件加载的内存索引（供 phonetics / matcher 毫秒级查询）
    equiv_groups: tuple[tuple[str, ...], ...] = ()
    phonetic_map: dict[str, str] = field(default_factory=dict)

    def to_sidecar_profile(self) -> dict:
        return {
            "code": self.code,
            "displayName": self.display_name,
            "allowEnglishMixing": bool(self.allow_english_mixing),
            "qwen": self.asr_qwen,
            "sensevoice": self.asr_sensevoice,
            "firered": self.asr_firered,
            "aligner": self.asr_aligner,
            "detectedAliases": list(self.detected_aliases),
        }

    def to_manifest_dict(self) -> dict:
        return {
            "schemaVersion": 1,
            "code": self.code,
            "displayName": self.display_name,
            "script": self.script,
            "allowEnglishMixing": bool(self.allow_english_mixing),
            "foldKatakana": bool(self.fold_katakana),
            "asr": {
                "qwen": self.asr_qwen,
                "sensevoice": self.asr_sensevoice,
                "firered": self.asr_firered,
                "aligner": self.asr_aligner,
                "detectedAliases": list(self.detected_aliases),
            },
            "thresholds": {
                "similarity": float(self.thresholds.get("similarity", 0.56)),
                "advance": float(self.thresholds.get("advance", 0.63)),
                "recover": float(self.thresholds.get("recover", 0.72)),
            },
            "switchCommands": list(self.switch_commands),
            "homophonesFile": self.homophones_file,
            "phoneticMapFile": self.phonetic_map_file,
            "voice": {
                "identifier": self.voice_identifier,
                "rate": int(self.voice_rate),
                "pitch": int(self.voice_pitch),
                "volume": int(self.voice_volume),
            },
            "sampleText": self.sample_text,
        }


def builtin_language_packs() -> dict[str, LanguagePack]:
    """内置默认核心语言：普通话（允许混英语）与粤语（允许混英语）。"""
    return {
        "zh": LanguagePack(
            code="zh",
            display_name="普通话",
            builtin=True,
            script="cjk",
            allow_english_mixing=True,
            asr_qwen="Chinese",
            asr_sensevoice="zh",
            asr_firered="zh",
            asr_aligner="Chinese",
            detected_aliases=("chinese", "mandarin", "zh", "cmn", "普通话"),
            thresholds={"similarity": 0.56, "advance": 0.63, "recover": 0.72},
            switch_commands=("切换普通话", "普通话模式", "改用普通话", "用普通话", "说普通话", "强制普通话"),
            sample_text="你好，这是普通话独立提词语音试听，支持 OK 和 English 混读。",
        ),
        "yue": LanguagePack(
            code="yue",
            display_name="粤语",
            builtin=True,
            script="cjk",
            allow_english_mixing=True,
            asr_qwen="Cantonese",
            asr_sensevoice="yue",
            asr_firered="auto",
            asr_aligner="Cantonese",
            detected_aliases=("cantonese", "yue", "粤语", "广东话"),
            thresholds={"similarity": 0.53, "advance": 0.60, "recover": 0.69},
            switch_commands=("切换粤语", "粤语模式", "改用粤语", "用粤语", "讲粤语", "广东话模式", "切换广东话", "强制粤语"),
            sample_text="你好，呢个系粤语独立提词语音试听，支持中英混唱。",
        ),
    }


# 供用户在界面一键快速创建的预设语言模板（含默认配套同音/近音示例）
LANGUAGE_TEMPLATES: dict[str, dict] = {
    "en": {
        "code": "en",
        "displayName": "英语",
        "script": "latin",
        "allowEnglishMixing": True,
        "foldKatakana": False,
        "asr": {
            "qwen": "English",
            "sensevoice": "en",
            "firered": "auto",
            "aligner": "English",
            "detectedAliases": ["english", "en", "eng", "英语", "英文"],
        },
        "thresholds": {"similarity": 0.54, "advance": 0.60, "recover": 0.69},
        "switchCommands": ["切换英语", "英语模式", "英文模式", "用英语", "说英语"],
        "sampleText": "Hello, this is the English prompter voice preview.",
        "defaultHomophones": (
            "# 英语唱歌/口语常见弱读与近音词组（每行一组，空格分隔）\n"
            "yeah ya yea\n"
            "love luv\n"
            "you u ya\n"
            "baby babe\n"
            "gonna going\n"
            "wanna want\n"
            "gotta got\n"
            "cause cuz because\n"
            "night nite\n"
            "through thru\n"
        ),
    },
    "ja": {
        "code": "ja",
        "displayName": "日语",
        "script": "kana",
        "allowEnglishMixing": True,
        "foldKatakana": True,
        "asr": {
            "qwen": "Japanese",
            "sensevoice": "ja",
            "firered": "unsupported",
            "aligner": "Japanese",
            "detectedAliases": ["japanese", "ja", "jpn", "日语", "日文"],
        },
        "thresholds": {"similarity": 0.53, "advance": 0.60, "recover": 0.69},
        "switchCommands": ["切换日语", "日语模式", "日文模式", "用日语"],
        "sampleText": "こんにちは、これは日本語プロンプターの音声テストです。",
        "defaultHomophones": (
            "# 日语常见助词与近音假名等价组（片假名会自动折叠为平假名）\n"
            "は わ\n"
            "へ え\n"
            "を お\n"
            "じ ぢ\n"
            "ず づ\n"
            "お う\n"
        ),
    },
    "ko": {
        "code": "ko",
        "displayName": "韩语",
        "script": "hangul",
        "allowEnglishMixing": True,
        "foldKatakana": False,
        "asr": {
            "qwen": "Korean",
            "sensevoice": "ko",
            "firered": "unsupported",
            "aligner": "Korean",
            "detectedAliases": ["korean", "ko", "kor", "韩语", "韩文"],
        },
        "thresholds": {"similarity": 0.53, "advance": 0.60, "recover": 0.69},
        "switchCommands": ["切换韩语", "韩语模式", "韩文模式", "用韩语"],
        "sampleText": "안녕하세요. 한국어 프롬프터 음성 테스트입니다.",
        "defaultHomophones": (
            "# 韩语唱歌常见近音字组\n"
            "애 에\n"
            "얘 예\n"
            "왜 웨 외\n"
        ),
    },
    "sichuan": {
        "code": "sichuan",
        "displayName": "四川话",
        "script": "cjk",
        "allowEnglishMixing": True,
        "foldKatakana": False,
        "asr": {
            "qwen": "Sichuan",
            "sensevoice": "zh",
            "firered": "auto",
            "aligner": "Chinese",
            "detectedAliases": ["sichuan", "sichuanese", "四川话", "川语"],
        },
        "thresholds": {"similarity": 0.52, "advance": 0.59, "recover": 0.68},
        "switchCommands": ["切换四川话", "四川话模式", "用四川话"],
        "sampleText": "你好，这是四川话独立提词语音试听。",
        "defaultHomophones": (
            "# 四川话高频近音字组（n/l、h/f、平翘舌）\n"
            "胡福湖扶夫\n"
            "花发画法\n"
            "南蓝男兰难拦\n"
            "师丝诗私时四\n"
        ),
    },
    "wu": {
        "code": "wu",
        "displayName": "吴语（上海话）",
        "script": "cjk",
        "allowEnglishMixing": True,
        "foldKatakana": False,
        "asr": {
            "qwen": "Wu",
            "sensevoice": "zh",
            "firered": "auto",
            "aligner": "Chinese",
            "detectedAliases": ["wu", "shanghainese", "吴语", "上海话"],
        },
        "thresholds": {"similarity": 0.52, "advance": 0.59, "recover": 0.68},
        "switchCommands": ["切换吴语", "上海话模式", "切换上海话"],
        "sampleText": "侬好，这是吴语独立提词语音试听。",
        "defaultHomophones": (
            "# 吴语常用同音/近音字组\n"
            "侬农浓\n"
            "阿拉啊拉\n"
            "伊一衣\n"
        ),
    },
    "minnan": {
        "code": "minnan",
        "displayName": "闽南语",
        "script": "cjk",
        "allowEnglishMixing": True,
        "foldKatakana": False,
        "asr": {
            "qwen": "Minnan",
            "sensevoice": "zh",
            "firered": "auto",
            "aligner": "Chinese",
            "detectedAliases": ["minnan", "hokkien", "taiwanese", "闽南语", "台语"],
        },
        "thresholds": {"similarity": 0.52, "advance": 0.59, "recover": 0.68},
        "switchCommands": ["切换闽南语", "闽南语模式", "台语模式"],
        "sampleText": "你好，这是闽南语独立提词语音试听。",
        "defaultHomophones": (
            "# 闽南语常见写音字同音组\n"
            "阮我\n"
            "汝你伊\n"
            "毋唔不无\n"
            "啥什甚\n"
        ),
    },
    "dongbei": {
        "code": "dongbei",
        "displayName": "东北话",
        "script": "cjk",
        "allowEnglishMixing": True,
        "foldKatakana": False,
        "asr": {
            "qwen": "Dongbei",
            "sensevoice": "zh",
            "firered": "auto",
            "aligner": "Chinese",
            "detectedAliases": ["dongbei", "northeastern", "东北话"],
        },
        "thresholds": {"similarity": 0.54, "advance": 0.61, "recover": 0.70},
        "switchCommands": ["切换东北话", "东北话模式"],
        "sampleText": "你好，这是东北话独立提词语音试听。",
        "defaultHomophones": "# 东北话常见近音字组\n啥沙杀\n咋扎杂\n",
    },
}


def validate_language_code(code: str) -> str:
    cleaned = (code or "").strip().lower()
    if cleaned in {"auto", "zh", "yue", "unknown", "status"}:
        raise ValueError(f"语言代码 '{cleaned}' 为系统保留代码，请使用其他英文小写代码（如 ja / ko / en / sichuan）")
    if not _CODE_RE.match(cleaned):
        raise ValueError("语言代码需为 2~24 位小写字母、数字、下划线或短横线，且以字母开头（例如 ja、en、minnan）")
    return cleaned


def parse_homophones_file(path: Path) -> tuple[tuple[str, ...], ...]:
    """解析同音/近音配套文件（支持 .txt 每行一组 或 .json 列表）。"""
    if not path.is_file():
        return ()
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    groups: list[tuple[str, ...]] = []
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(raw)
        except Exception:
            return ()
        items = data if isinstance(data, list) else (data.get("groups") if isinstance(data, dict) else [])
        for entry in items or []:
            if isinstance(entry, str):
                tokens = _split_homophone_line(entry)
            elif isinstance(entry, list):
                tokens = tuple(str(x).strip().lower() for x in entry if str(x).strip())
            else:
                tokens = ()
            if len(tokens) >= 2:
                groups.append(tokens)
        return tuple(groups)

    for line in raw.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        tokens = _split_homophone_line(line)
        if len(tokens) >= 2:
            groups.append(tokens)
    return tuple(groups)


def _split_homophone_line(line: str) -> tuple[str, ...]:
    if re.search(r"[\s,，;；/]+", line):
        parts = [p.strip().lower() for p in re.split(r"[\s,，;；/]+", line) if p.strip()]
    else:
        parts = [ch.lower() for ch in line if ch.strip()]
    # 去重保序
    seen: set[str] = set()
    uniq: list[str] = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return tuple(uniq)


def parse_phonetic_map_file(path: Path) -> dict[str, str]:
    """解析自定义音素映射配套文件（支持 .json 字典，或 .tsv/.txt/.csv 的 `字/词<TAB/空格/=>读音`）。"""
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    mapping: dict[str, str] = {}
    if path.suffix.lower() == ".json":
        try:
            data = json.loads(raw)
        except Exception:
            return {}
        if isinstance(data, dict):
            for k, v in data.items():
                ks, vs = str(k).strip().lower(), str(v).strip().lower()
                if ks and vs:
                    mapping[ks] = vs
        return mapping

    for line in raw.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if "\t" in line:
            parts = line.split("\t", 1)
        elif "=" in line:
            parts = line.split("=", 1)
        elif "," in line:
            parts = line.split(",", 1)
        else:
            parts = line.split(None, 1)
        if len(parts) == 2:
            k, v = parts[0].strip().lower(), parts[1].strip().lower()
            if k and v:
                mapping[k] = v
    return mapping


def _load_pack_from_dir(folder: Path) -> LanguagePack | None:
    manifest_file = folder / "language.json"
    if not manifest_file.is_file():
        return None
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    code = str(data.get("code") or folder.name).strip().lower()
    if not _CODE_RE.match(code) or code in {"auto", "zh", "yue", "unknown", "status"}:
        return None
    display_name = str(data.get("displayName") or code).strip() or code
    script = str(data.get("script") or "mixed").strip().lower()
    if script not in _VALID_SCRIPTS:
        script = "mixed"
    asr = data.get("asr") if isinstance(data.get("asr"), dict) else {}
    thr_raw = data.get("thresholds") if isinstance(data.get("thresholds"), dict) else {}
    voice = data.get("voice") if isinstance(data.get("voice"), dict) else {}
    homophones_rel = str(data.get("homophonesFile") or "").strip()
    phonetic_rel = str(data.get("phoneticMapFile") or "").strip()

    # 若未显式写文件名但目录内存在默认配套文件，自动发现！
    if not homophones_rel:
        for cand in ("homophones.txt", "homophones.json"):
            if (folder / cand).is_file():
                homophones_rel = cand
                break
    if not phonetic_rel:
        for cand in ("phonetic_map.tsv", "phonetic_map.json", "phonetic_map.txt"):
            if (folder / cand).is_file():
                phonetic_rel = cand
                break

    equiv_groups = parse_homophones_file(folder / homophones_rel) if homophones_rel else ()
    phonetic_map = parse_phonetic_map_file(folder / phonetic_rel) if phonetic_rel else {}

    aliases_raw = asr.get("detectedAliases") or [code, display_name.lower()]
    aliases = tuple(str(a).strip().lower() for a in aliases_raw if str(a).strip())
    cmds_raw = data.get("switchCommands") or [f"切换{display_name}", f"{display_name}模式"]
    switch_cmds = tuple(str(c).strip() for c in cmds_raw if str(c).strip())

    qwen_lang = asr.get("qwen")
    aligner_lang = asr.get("aligner")
    return LanguagePack(
        code=code,
        display_name=display_name,
        builtin=False,
        script=script,
        allow_english_mixing=bool(data.get("allowEnglishMixing", True)),
        fold_katakana=bool(data.get("foldKatakana", script == "kana")),
        asr_qwen=(str(qwen_lang).strip() if qwen_lang else None),
        asr_sensevoice=str(asr.get("sensevoice") or "auto").strip().lower(),
        asr_firered=str(asr.get("firered") or "auto").strip().lower(),
        asr_aligner=(str(aligner_lang).strip() if aligner_lang else None),
        detected_aliases=aliases,
        thresholds={
            "similarity": max(0.35, min(0.90, float(thr_raw.get("similarity", 0.54)))),
            "advance": max(0.40, min(0.92, float(thr_raw.get("advance", 0.61)))),
            "recover": max(0.45, min(0.95, float(thr_raw.get("recover", 0.70)))),
        },
        switch_commands=switch_cmds,
        homophones_file=homophones_rel,
        phonetic_map_file=phonetic_rel,
        voice_identifier=str(voice.get("identifier") or ""),
        voice_rate=max(0, min(100, int(voice.get("rate", 58)))),
        voice_pitch=max(0, min(100, int(voice.get("pitch", 50)))),
        voice_volume=max(0, min(100, int(voice.get("volume", 100)))),
        sample_text=str(data.get("sampleText") or f"{display_name} voice preview."),
        directory=str(folder),
        equiv_groups=equiv_groups,
        phonetic_map=phonetic_map,
    )


class LanguagePackRegistry:
    """统一管理内置（普通话/粤语）与用户扩展语言包及配套文件。"""

    def __init__(self, directory: str | Path = DEFAULT_LANGUAGES_DIR):
        self._dir = Path(directory or DEFAULT_LANGUAGES_DIR)
        self._packs: dict[str, LanguagePack] = {}
        self.reload()

    @property
    def directory(self) -> Path:
        return self._dir

    def set_directory(self, directory: str | Path) -> None:
        self._dir = Path(directory or DEFAULT_LANGUAGES_DIR)
        self.reload()

    def reload(self) -> dict[str, LanguagePack]:
        packs = builtin_language_packs()
        if self._dir.is_dir():
            for entry in sorted(self._dir.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_dir():
                    pack = _load_pack_from_dir(entry)
                    if pack is not None:
                        packs[pack.code] = pack
        self._packs = packs
        return dict(self._packs)

    def all_packs(self) -> list[LanguagePack]:
        return list(self._packs.values())

    def custom_packs(self) -> list[LanguagePack]:
        return [p for p in self._packs.values() if not p.builtin]

    def get(self, code: str) -> LanguagePack | None:
        return self._packs.get((code or "").strip().lower())

    def display_name(self, code: str) -> str:
        if code == "auto":
            return "自动识别（默认普通话/粤语，允许混英语）"
        pack = self.get(code)
        return pack.display_name if pack else (code or "普通话")

    def language_choices(self) -> dict[str, str]:
        """返回供设置页使用的有序语言下拉字典（默认仅自动/普通话/粤语，追加用户扩展语言）。"""
        choices: dict[str, str] = {
            "auto": "自动识别（普通话/粤语，默认允许混英语）",
            "zh": "普通话（默认允许混英语）",
            "yue": "粤语（默认允许混英语）",
        }
        for pack in self.custom_packs():
            mix_note = "，允许混英语" if pack.allow_english_mixing and pack.code != "en" else ""
            choices[pack.code] = f"{pack.display_name}（扩展：{pack.code}{mix_note}）"
        return choices

    def sidecar_profiles(self) -> dict[str, dict]:
        return {code: pack.to_sidecar_profile() for code, pack in self._packs.items()}

    def save_pack(
        self,
        pack: LanguagePack,
        *,
        homophones_source: str | Path | None = None,
        homophones_text: str | None = None,
        phonetic_source: str | Path | None = None,
        phonetic_text: str | None = None,
    ) -> LanguagePack:
        """创建或更新自定义语言包及其配套文件，并立即热重载。"""
        code = validate_language_code(pack.code)
        folder = self._dir / code
        folder.mkdir(parents=True, exist_ok=True)

        homophones_rel = pack.homophones_file
        if homophones_source:
            src = Path(homophones_source)
            if not src.is_file():
                raise FileNotFoundError(f"找不到同音配套文件：{src}")
            dst_name = "homophones.json" if src.suffix.lower() == ".json" else "homophones.txt"
            if src.resolve() != (folder / dst_name).resolve():
                shutil.copy2(src, folder / dst_name)
            homophones_rel = dst_name
        elif homophones_text is not None:
            dst_name = homophones_rel or "homophones.txt"
            (folder / dst_name).write_text(homophones_text, encoding="utf-8")
            homophones_rel = dst_name

        phonetic_rel = pack.phonetic_map_file
        if phonetic_source:
            src = Path(phonetic_source)
            if not src.is_file():
                raise FileNotFoundError(f"找不到音素映射配套文件：{src}")
            dst_name = "phonetic_map.json" if src.suffix.lower() == ".json" else "phonetic_map.tsv"
            if src.resolve() != (folder / dst_name).resolve():
                shutil.copy2(src, folder / dst_name)
            phonetic_rel = dst_name
        elif phonetic_text is not None:
            dst_name = phonetic_rel or "phonetic_map.tsv"
            (folder / dst_name).write_text(phonetic_text, encoding="utf-8")
            phonetic_rel = dst_name

        pack.code = code
        pack.builtin = False
        pack.homophones_file = homophones_rel
        pack.phonetic_map_file = phonetic_rel
        pack.directory = str(folder)

        manifest_path = folder / "language.json"
        tmp = manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(pack.to_manifest_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, manifest_path)
        self.reload()
        loaded = self.get(code)
        assert loaded is not None
        return loaded

    def create_from_template(self, template_key: str) -> LanguagePack:
        tpl = LANGUAGE_TEMPLATES.get(template_key)
        if not tpl:
            raise ValueError(f"未知语言模板：{template_key}")
        asr = tpl.get("asr") or {}
        pack = LanguagePack(
            code=tpl["code"],
            display_name=tpl["displayName"],
            builtin=False,
            script=tpl.get("script", "mixed"),
            allow_english_mixing=bool(tpl.get("allowEnglishMixing", True)),
            fold_katakana=bool(tpl.get("foldKatakana", False)),
            asr_qwen=asr.get("qwen"),
            asr_sensevoice=asr.get("sensevoice", "auto"),
            asr_firered=asr.get("firered", "auto"),
            asr_aligner=asr.get("aligner"),
            detected_aliases=tuple(asr.get("detectedAliases") or ()),
            thresholds=dict(tpl.get("thresholds") or {"similarity": 0.54, "advance": 0.61, "recover": 0.70}),
            switch_commands=tuple(tpl.get("switchCommands") or ()),
            sample_text=tpl.get("sampleText", ""),
        )
        return self.save_pack(pack, homophones_text=tpl.get("defaultHomophones"))

    def delete_pack(self, code: str) -> bool:
        cleaned = (code or "").strip().lower()
        pack = self.get(cleaned)
        if pack is None or pack.builtin:
            return False
        folder = self._dir / cleaned
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        self.reload()
        return True

    def export_pack(self, code: str, zip_path: str | Path) -> Path:
        pack = self.get(code)
        if pack is None or pack.builtin or not pack.directory:
            raise ValueError(f"仅支持导出用户扩展语言包：{code}")
        folder = Path(pack.directory)
        out = Path(zip_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(folder.rglob("*")):
                if item.is_file():
                    zf.write(item, f"{pack.code}/{item.relative_to(folder).as_posix()}")
        os.replace(tmp, out)
        return out

    def import_pack(self, source_path: str | Path) -> LanguagePack:
        """导入用户语言包文件夹或 .zip 压缩包（含 language.json 与全部配套文件）。"""
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"找不到语言包路径：{src}")
        tmp_dir: Path | None = None
        try:
            search_root = src
            if src.is_file():
                if src.suffix.lower() != ".zip":
                    raise ValueError("语言包文件仅支持 .zip 压缩包或文件夹")
                tmp_dir = Path(tempfile.mkdtemp(prefix="vp2-lang-import-"))
                with zipfile.ZipFile(src, "r") as zf:
                    zf.extractall(tmp_dir)
                search_root = tmp_dir
            manifests = list(search_root.rglob("language.json"))
            if not manifests:
                raise ValueError("所选语言包中缺少 language.json 配置文件")
            pack_root = manifests[0].parent
            parsed = _load_pack_from_dir(pack_root)
            if parsed is None:
                raise ValueError("language.json 格式无效或语言代码为系统保留值")
            target_dir = self._dir / parsed.code
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            if target_dir.exists() and target_dir.resolve() != pack_root.resolve():
                shutil.rmtree(target_dir, ignore_errors=True)
            if not target_dir.exists() or target_dir.resolve() != pack_root.resolve():
                shutil.copytree(pack_root, target_dir)
            self.reload()
            loaded = self.get(parsed.code)
            assert loaded is not None
            return loaded
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)


# 全局默认注册表（由 Controller 启动时按设置目录初始化；无初始化时自动带入内置 zh/yue）
_GLOBAL_REGISTRY = LanguagePackRegistry(DEFAULT_LANGUAGES_DIR)


def get_registry() -> LanguagePackRegistry:
    return _GLOBAL_REGISTRY
