"""NVDA 配置持久化封装，兼容纯 Python 单元测试回退存储。"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import re

try:
    import config as _nvda_config
    if not hasattr(_nvda_config, "conf"):
        _nvda_config = None
except ImportError:
    _nvda_config = None

try:
    import globalVars as _nvda_globalVars
except ImportError:
    _nvda_globalVars = None

from .config import DEFAULTS

SECTION = "voicePrompterV2"

SPEC = {
    "mode": f'string(default="{DEFAULTS["mode"]}")',
    "language": f'string(default="{DEFAULTS["language"]}")',
    "tier": f'string(default="{DEFAULTS["tier"]}")',
    "computeDevice": f'string(default="{DEFAULTS["computeDevice"]}")',
    "matchPreset": f'string(default="{DEFAULTS["matchPreset"]}")',
    "phoneticMatching": f'boolean(default={DEFAULTS["phoneticMatching"]})',
    "promptTiming": f'string(default="{DEFAULTS["promptTiming"]}")',
    "promptLength": f'string(default="{DEFAULTS["promptLength"]}")',
    "followSpeakingRate": f'boolean(default={DEFAULTS["followSpeakingRate"]})',
    "commandLayerSticky": f'boolean(default={DEFAULTS["commandLayerSticky"]})',
    "clipboardMonitor": f'boolean(default={DEFAULTS["clipboardMonitor"]})',
    "restoreSession": f'boolean(default={DEFAULTS["restoreSession"]})',
    "stallReminderEnabled": f'boolean(default={DEFAULTS["stallReminderEnabled"]})',
    "stallReminderSeconds": f'float(min=0.8, max=8.0, default={DEFAULTS["stallReminderSeconds"]})',
    "lookaheadMarginSeconds": f'float(min=0.0, max=3.0, default={DEFAULTS["lookaheadMarginSeconds"]})',
    "minLookaheadSeconds": f'float(min=0.5, max=4.0, default={DEFAULTS["minLookaheadSeconds"]})',
    "maxLookaheadSeconds": f'float(min=1.2, max=8.0, default={DEFAULTS["maxLookaheadSeconds"]})',
    "syncWithSystemMedia": f'boolean(default={DEFAULTS["syncWithSystemMedia"]})',
    "interludeCueBeep": f'boolean(default={DEFAULTS["interludeCueBeep"]})',
    "interludeThresholdSeconds": f'float(min=3.0, max=20.0, default={DEFAULTS["interludeThresholdSeconds"]})',
    "allowOnlineLyrics": f'boolean(default={DEFAULTS["allowOnlineLyrics"]})',
    "lyricsDirectory": 'string(default="")',
    "audioBackend": f'string(default="{DEFAULTS["audioBackend"]}")',
    "wasapiDevice": 'string(default="")',
    "asioDevice": 'string(default="")',
    "asioChannel": 'integer(min=0, max=63, default=0)',
    "vadMode": f'string(default="{DEFAULTS["vadMode"]}")',
    "contextBiasing": f'boolean(default={DEFAULTS["contextBiasing"]})',
    "filterNonSpeechEvents": f'boolean(default={DEFAULTS["filterNonSpeechEvents"]})',
    "promptVoice": 'string(default="")',
    "promptRate": f'integer(min=0, max=100, default={DEFAULTS["promptRate"]})',
    "promptPitch": f'integer(min=0, max=100, default={DEFAULTS["promptPitch"]})',
    "promptVolume": f'integer(min=0, max=100, default={DEFAULTS["promptVolume"]})',
    "promptVoiceYue": 'string(default="")',
    "promptRateYue": f'integer(min=0, max=100, default={DEFAULTS["promptRateYue"]})',
    "promptPitchYue": f'integer(min=0, max=100, default={DEFAULTS["promptPitchYue"]})',
    "promptVolumeYue": f'integer(min=0, max=100, default={DEFAULTS["promptVolumeYue"]})',
    "promptOutputDevice": f'string(default="{DEFAULTS["promptOutputDevice"]}")',
    "promptEarChannel": f'string(default="{DEFAULTS["promptEarChannel"]}")',
    "voiceDriverProfiles": 'string(default="{}")',
    "voiceCommandsEnabled": f'boolean(default={DEFAULTS["voiceCommandsEnabled"]})',
    "voiceCommandPrefix": 'string(default="")',
    "voiceCommandsAllowWhileFollowing": f'boolean(default={DEFAULTS["voiceCommandsAllowWhileFollowing"]})',
    "voiceCommands": 'string(default="{}")',
    "voiceCommandsDisabled": 'string(default="[]")',
    "modelDirectory": 'string(default="")',
    "languagesDirectory": 'string(default="")',
    "recognizerRuntimeDirectory": 'string(default="")',
    "documentDirectory": 'string(default="")',
    "downloadMirror": f'string(default="{DEFAULTS["downloadMirror"]}")',
}

_FALLBACK_STORE: dict = deepcopy(DEFAULTS)
_INITIALIZED = False
_VOICE_PROFILES_FILE_OVERRIDE: Path | None = None
_VOICE_PROFILES_FILENAME = "voicePrompterV2_voice_profiles.json"


def _voice_profiles_file_path() -> Path | None:
    """返回独立的语音接口参数 JSON 文件路径（按 NVDA 配置目录隔离，避免 ConfigObj 转义与未保存丢失）。"""
    if _VOICE_PROFILES_FILE_OVERRIDE is not None:
        return _VOICE_PROFILES_FILE_OVERRIDE
    if _nvda_config is None:
        return None
    cfg_path = getattr(getattr(_nvda_globalVars, "appArgs", None), "configPath", None) if _nvda_globalVars else None
    if cfg_path:
        return Path(str(cfg_path)) / _VOICE_PROFILES_FILENAME
    try:
        import NVDAState
        if getattr(NVDAState.WritePaths, "configDir", None):
            return Path(str(NVDAState.WritePaths.configDir)) / _VOICE_PROFILES_FILENAME
    except Exception:
        pass
    return None


def set_voice_profiles_file_for_test(path: str | Path | None) -> None:
    """仅供自动化测试指定独立的语音接口参数文件路径。"""
    global _VOICE_PROFILES_FILE_OVERRIDE
    _VOICE_PROFILES_FILE_OVERRIDE = Path(path) if path else None


def _read_profiles_sidecar_file() -> dict[str, dict]:
    p = _voice_profiles_file_path()
    if p is None or not p.is_file():
        return {}
    try:
        parsed = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            return {str(k): dict(v) for k, v in parsed.items() if isinstance(v, dict)}
    except Exception:
        pass
    return {}


def _write_profiles_sidecar_file(profiles: dict[str, dict]) -> None:
    p = _voice_profiles_file_path()
    if p is None:
        return
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(profiles, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except Exception:
        pass


def _normalize_profile_entry(entry: dict) -> dict:
    return {
        "voice": str(entry.get("voice") or ""),
        "rate": max(0, min(100, int(entry.get("rate", DEFAULTS["promptRate"])))),
        "pitch": max(0, min(100, int(entry.get("pitch", DEFAULTS["promptPitch"])))),
        "volume": max(0, min(100, int(entry.get("volume", DEFAULTS["promptVolume"])))),
    }


def _clean_profiles_map(profiles: dict | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for k, v in (profiles or {}).items():
        if isinstance(v, dict) and str(k).strip():
            try:
                out[str(k).strip()] = _normalize_profile_entry(v)
            except Exception:
                continue
    return out


def save_to_disk() -> bool:
    """将当前配置（含语音接口参数）立即落盘，避免 NVDA 未勾选退出保存时丢失设置。"""
    initialize()
    profiles = get_voice_driver_profiles()
    if profiles:
        _write_profiles_sidecar_file(profiles)
    if _nvda_config is None:
        return True
    try:
        _nvda_config.conf.save()
        return True
    except Exception:
        return False


def initialize() -> None:
    global _INITIALIZED
    if _INITIALIZED:
        return
    if _nvda_config is not None:
        _nvda_config.conf.spec[SECTION] = dict(SPEC)
    _INITIALIZED = True


def _resolve_default(key: str):
    return DEFAULTS.get(key)


def get(key: str, default=None):
    initialize()
    if _nvda_config is not None:
        try:
            value = _nvda_config.conf[SECTION][key]
        except Exception:
            value = _resolve_default(key) if default is None else default
    else:
        value = _FALLBACK_STORE.get(key, _resolve_default(key) if default is None else default)
    if key in {"modelDirectory", "lyricsDirectory", "languagesDirectory"} and not value:
        return DEFAULTS[key]
    return value


def get_all() -> dict:
    initialize()
    return {key: get(key) for key in DEFAULTS}


def update(values: dict) -> None:
    initialize()
    for key, value in values.items():
        if key not in DEFAULTS:
            continue
        if key == "voiceDriverProfiles":
            parsed: dict = {}
            if isinstance(value, dict):
                parsed = _clean_profiles_map(value)
                value = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            else:
                try:
                    raw_obj = json.loads(str(value or "{}"))
                    if isinstance(raw_obj, dict):
                        parsed = _clean_profiles_map(raw_obj)
                        value = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
                except Exception:
                    parsed = {}
            _write_profiles_sidecar_file(parsed)
        if _nvda_config is not None:
            try:
                _nvda_config.conf[SECTION][key] = value
            except Exception:
                _FALLBACK_STORE[key] = value
        else:
            _FALLBACK_STORE[key] = value


def reset_fallback() -> None:
    """仅供自检重置内存配置。"""
    _FALLBACK_STORE.clear()
    _FALLBACK_STORE.update(deepcopy(DEFAULTS))


# ---------- 按语音接口记住各自参数（音色/语速/语调/音量） ----------
def get_voice_driver_profiles() -> dict[str, dict]:
    merged: dict[str, dict] = {}
    raw = get("voiceDriverProfiles") or "{}"
    if isinstance(raw, dict):
        merged.update(_clean_profiles_map(raw))
    else:
        try:
            parsed = json.loads(str(raw))
            if isinstance(parsed, dict):
                merged.update(_clean_profiles_map(parsed))
        except Exception:
            pass
    file_profiles = _read_profiles_sidecar_file()
    if file_profiles:
        merged.update(_clean_profiles_map(file_profiles))
    return deepcopy(merged)


def get_voice_driver_profile(driver: str, lang: str = "", profiles: dict | None = None) -> dict | None:
    """优先查找 (lang, driver) 专属记忆参数，其次回退该 driver 的通用记忆参数。"""
    drv = (driver or "").strip()
    if not drv:
        return None
    data = profiles if isinstance(profiles, dict) else get_voice_driver_profiles()
    if lang:
        scoped = data.get(f"{lang}:{drv}")
        if isinstance(scoped, dict):
            return _normalize_profile_entry(scoped)
    generic = data.get(drv)
    if isinstance(generic, dict):
        return _normalize_profile_entry(generic)
    return None


def set_voice_driver_profile_in_map(
    profiles: dict,
    driver: str,
    *,
    voice: str = "",
    rate: int = 58,
    pitch: int = 50,
    volume: int = 100,
    lang: str = "",
) -> dict:
    drv = (driver or "").strip()
    if not drv:
        return profiles
    entry = {
        "voice": str(voice or ""),
        "rate": max(0, min(100, int(rate))),
        "pitch": max(0, min(100, int(pitch))),
        "volume": max(0, min(100, int(volume))),
    }
    if lang:
        profiles[f"{lang}:{drv}"] = dict(entry)
    profiles[drv] = dict(entry)
    return profiles


def save_voice_driver_profiles(profiles: dict) -> None:
    cleaned = _clean_profiles_map(profiles)
    _write_profiles_sidecar_file(cleaned)
    update({"voiceDriverProfiles": json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))})
    save_to_disk()


# ---------- 自定义语音命令关键字 ----------
_CMD_SPLIT_RE = re.compile(r"[,，、;；\r\n]+")


def parse_keyword_string(raw: str) -> list[str]:
    out: list[str] = []
    for part in _CMD_SPLIT_RE.split(str(raw or "")):
        item = part.strip()
        if item and item not in out:
            out.append(item)
    return out


def get_voice_commands_overrides() -> dict[str, list[str]]:
    raw = get("voiceCommands") or "{}"
    if isinstance(raw, dict):
        parsed = raw
    else:
        try:
            parsed = json.loads(str(raw))
        except Exception:
            parsed = {}
    if not isinstance(parsed, dict):
        return {}
    result: dict[str, list[str]] = {}
    for key, val in parsed.items():
        if isinstance(val, list):
            result[str(key)] = [str(x).strip() for x in val if str(x).strip()]
        elif isinstance(val, str):
            result[str(key)] = parse_keyword_string(val)
    return result


def get_disabled_voice_commands() -> set[str]:
    raw = get("voiceCommandsDisabled") or "[]"
    if isinstance(raw, (list, tuple, set)):
        parsed = list(raw)
    else:
        try:
            parsed = json.loads(str(raw))
        except Exception:
            parsed = []
    if not isinstance(parsed, list):
        return set()
    return {str(k).strip() for k in parsed if str(k).strip()}


def get_effective_voice_commands(custom_packs=None, *, include_disabled: bool = False) -> dict[str, list[str]]:
    from .config import DEFAULT_VOICE_COMMANDS
    effective = {k: list(v) for k, v in DEFAULT_VOICE_COMMANDS.items()}
    if custom_packs:
        for pack in custom_packs:
            code = getattr(pack, "code", "")
            cmds = list(getattr(pack, "switch_commands", ()) or ())
            if code:
                if not cmds:
                    name = getattr(pack, "display_name", code)
                    cmds = [f"切换到{name}", f"切换{name}"]
                effective[f"lang_{code}"] = cmds
    overrides = get_voice_commands_overrides()
    for key, phrases in overrides.items():
        if include_disabled and not phrases and key in effective:
            continue
        effective[key] = list(phrases)
    if not include_disabled:
        for key in get_disabled_voice_commands():
            if key in effective:
                effective[key] = []
    return effective


def save_voice_commands_overrides(overrides: dict[str, list[str]], disabled: list[str] | set[str] | None = None) -> None:
    cleaned = {
        str(k): [str(x).strip() for x in (v or []) if str(x).strip()]
        for k, v in (overrides or {}).items()
    }
    payload = {"voiceCommands": json.dumps(cleaned, ensure_ascii=False, separators=(",", ":"))}
    if disabled is not None:
        dis_list = sorted({str(k).strip() for k in disabled if str(k).strip()})
        payload["voiceCommandsDisabled"] = json.dumps(dis_list, ensure_ascii=False, separators=(",", ":"))
    update(payload)
