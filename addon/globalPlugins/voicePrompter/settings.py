"""NVDA 配置持久化封装，兼容纯 Python 单元测试回退存储。"""
from __future__ import annotations

from copy import deepcopy

try:
    import config as _nvda_config
    if not hasattr(_nvda_config, "conf"):
        _nvda_config = None
except ImportError:
    _nvda_config = None

from .config import DEFAULTS

SECTION = "voicePrompterV2"

SPEC = {
    "mode": f'string(default="{DEFAULTS["mode"]}")',
    "language": f'string(default="{DEFAULTS["language"]}")',
    "tier": f'string(default="{DEFAULTS["tier"]}")',
    "matchPreset": f'string(default="{DEFAULTS["matchPreset"]}")',
    "phoneticMatching": f'boolean(default={DEFAULTS["phoneticMatching"]})',
    "promptTiming": f'string(default="{DEFAULTS["promptTiming"]}")',
    "promptLength": f'string(default="{DEFAULTS["promptLength"]}")',
    "followSpeakingRate": f'boolean(default={DEFAULTS["followSpeakingRate"]})',
    "commandLayerSticky": f'boolean(default={DEFAULTS["commandLayerSticky"]})',
    "clipboardMonitor": f'boolean(default={DEFAULTS["clipboardMonitor"]})',
    "restoreSession": f'boolean(default={DEFAULTS["restoreSession"]})',
    "lookaheadMarginSeconds": f'float(min=0.2, max=3.0, default={DEFAULTS["lookaheadMarginSeconds"]})',
    "minLookaheadSeconds": f'float(min=0.8, max=4.0, default={DEFAULTS["minLookaheadSeconds"]})',
    "maxLookaheadSeconds": f'float(min=2.0, max=8.0, default={DEFAULTS["maxLookaheadSeconds"]})',
    "syncWithSystemMedia": f'boolean(default={DEFAULTS["syncWithSystemMedia"]})',
    "interludeCueBeep": f'boolean(default={DEFAULTS["interludeCueBeep"]})',
    "interludeThresholdSeconds": f'float(min=3.0, max=20.0, default={DEFAULTS["interludeThresholdSeconds"]})',
    "allowOnlineLyrics": f'boolean(default={DEFAULTS["allowOnlineLyrics"]})',
    "lyricsDirectory": 'string(default="")',
    "acrHost": 'string(default="")',
    "acrAccessKey": 'string(default="")',
    "acrAccessSecret": 'string(default="")',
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
    "modelDirectory": 'string(default="")',
    "languagesDirectory": 'string(default="")',
    "recognizerRuntimeDirectory": 'string(default="")',
    "documentDirectory": 'string(default="")',
    "downloadMirror": f'string(default="{DEFAULTS["downloadMirror"]}")',
}

_FALLBACK_STORE: dict = deepcopy(DEFAULTS)
_INITIALIZED = False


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
    if key == "tier" and str(value or "").strip().lower() == "whisper":
        return "auto"
    return value


def get_all() -> dict:
    initialize()
    return {key: get(key) for key in DEFAULTS}


def update(values: dict) -> None:
    initialize()
    for key, value in values.items():
        if key not in DEFAULTS:
            continue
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
