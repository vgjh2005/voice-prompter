"""Sidecar 后台服务常量与配置。"""
from __future__ import annotations

import os
from pathlib import Path

PROTOCOL_VERSION = 2
SAMPLE_RATE = 16000
BLOCK_SECONDS = 0.05
WINDOW_SECONDS = 2.6
STEP_SECONDS = 0.18
HEARTBEAT_SECONDS = 3.0

DEFAULT_DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "VoicePrompterV2"
DEFAULT_MODEL_DIR = str(DEFAULT_DATA_ROOT / "models")
DEFAULT_LYRICS_DIR = str(DEFAULT_DATA_ROOT / "lyrics")

TIER_VRAM_GIB = {
    "low": 0.0,
    "medium_gguf": 1.2,
    "high_gguf": 2.8,
    "firered": 0.0,
    "medium": 2.5,
    "high": 5.5,
}
