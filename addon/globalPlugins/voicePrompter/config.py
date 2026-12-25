"""Voice Prompter 2.0 统一常量、默认设置与模式配置。"""
from __future__ import annotations

import os
from pathlib import Path

ADDON_NAME = "voicePrompter"
ADDON_VERSION = "0.1.0"

# 三种核心模式：
# - speech: 演讲/朗读模式
# - singing_live: 弹唱 / 清唱自由跟唱模式（允许自由变速，音素容错高，提前触发）
# - singing_accompaniment: 伴奏同步跟唱模式（结合 LRC 时间轴 + SMTC/时钟同步，前奏/间奏精准开唱前报词）
VALID_MODES = ("speech", "singing_live", "singing_accompaniment")
MODE_LABELS = {
    "speech": "演讲",
    "singing_live": "弹唱与清唱",
    "singing_accompaniment": "伴奏同步",
}

TIER_LABELS = {
    "auto": "自动选择（推荐）",
    "low": "轻量档（SenseVoiceSmall Q8，纯 CPU 开箱即用）",
    "medium_gguf": "轻量 GPU 档（Qwen3-ASR-0.6B Q8_0 GGUF，Vulkan/CPU 免 PyTorch）",
    "high_gguf": "高精 GPU 档（Qwen3-ASR-1.7B Q8_0 GGUF，Vulkan/CPU 免 PyTorch）",
    "medium": "平衡档（Qwen3-ASR-0.6B 原精度 PyTorch）",
    "high": "高精度档（Qwen3-ASR-1.7B 原精度 PyTorch）",
    "firered": "FireRedASR-AED-L（中文/方言/带伴奏演唱，免 PyTorch）",
}

COMPUTE_DEVICE_LABELS = {
    "auto": "自动选择（推荐，Vulkan GPU 优先，失败自动回退 CPU）",
    "gpu": "优先 GPU（Vulkan 加速）",
    "cpu": "仅 CPU（不占用显存）",
}

DOWNLOAD_MIRROR_LABELS = {
    "cn_direct": "国内高速直连（ModelScope + 清华/南大/阿里镜像，绕过代理省流量，推荐）",
    "auto": "自动选择（ModelScope 优先，失败回退 HuggingFace）",
    "official": "海外官方源（HuggingFace + PyPI / PyTorch 官方）",
}

LANGUAGE_LABELS = {
    "auto": "自动识别（普通话/粤语，默认允许混英语）",
    "zh": "普通话（默认允许混英语）",
    "yue": "粤语（默认允许混英语）",
}

TIMING_LABELS = {
    "very_early": "极早（适合快歌/弹唱，45%）",
    "early": "稍早（58%）",
    "standard": "标准（72%）",
    "late": "稍晚（84%）",
}

LENGTH_LABELS = {
    "full": "完整句",
    "short": "优先短提示",
    "auto": "智能自适应（慢歌完整，快歌短提示）",
}

PRESET_LABELS = {
    "sensitive": "灵敏（高容错，推荐弹唱）",
    "standard": "标准（均衡）",
    "conservative": "保守（防误跳）",
}

EAR_CHANNEL_LABELS = {
    "both": "双耳正常输出",
    "left": "仅左耳提词（右耳静音，适合单耳耳返）",
    "right": "仅右耳提词（左耳静音，适合单耳耳返）",
}

BACKEND_LABELS = {
    "wasapi": "WASAPI（系统默认与通用麦克风）",
    "asio": "ASIO（专业声卡低延迟通道）",
}

MICROPHONE_LABELS = {
    "idle": "未采集",
    "loading": "模型加载中，未采集",
    "capturing": "正在采集",
    "mock": "模拟采集",
    "released": "已释放",
    "error": "采集异常",
}

DEFAULT_DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "VoicePrompterV2"
DEFAULT_MODEL_DIR = str(DEFAULT_DATA_ROOT / "models")
DEFAULT_LYRICS_DIR = str(DEFAULT_DATA_ROOT / "lyrics")
DEFAULT_LANGUAGES_DIR = str(DEFAULT_DATA_ROOT / "languages")
DEFAULT_RUNTIME_DIR = ""

DEFAULTS = {
    # 基础与模式
    "mode": "speech",
    "language": "auto",
    "tier": "auto",
    "computeDevice": "auto",
    "matchPreset": "standard",
    "phoneticMatching": True,
    "promptTiming": "standard",
    "promptLength": "auto",
    "followSpeakingRate": True,
    "commandLayerSticky": False,
    "clipboardMonitor": False,
    "restoreSession": True,

    # 句内忘词/卡壳自动提醒（读到一半或读完没接上时及时续词）
    "stallReminderEnabled": True,
    "stallReminderSeconds": 2.0,

    # 唱歌提前提词（LRC 时间轴 + 伴奏/弹唱；min/max 由单一提前余量算法自动推导）
    "lookaheadMarginSeconds": 0.2,      # 念完提词后留给歌手吸气准备的反应余量（秒）
    "minLookaheadSeconds": 0.7,         # 兼容旧配置字段（运行时由算法根据余量自动计算）
    "maxLookaheadSeconds": 2.0,         # 兼容旧配置字段（运行时由算法根据余量自动计算）
    "syncWithSystemMedia": True,        # 伴奏模式同步外部播放器时间进度（MPC-HC / SMTC）
    "interludeCueBeep": False,          # 已停用（保留键以兼容旧配置）
    "interludeThresholdSeconds": 7.0,   # 弹唱模式下超过此间隔视为长间奏

    # 本地歌词曲库目录（仅用于读取本地离线曲库与手动打轴保存）
    "allowOnlineLyrics": True,
    "lyricsDirectory": DEFAULT_LYRICS_DIR,

    # 音频输入、VAD 与识别增强
    "audioBackend": "wasapi",
    "wasapiDevice": "",
    "asioDevice": "",
    "asioChannel": 0,
    "vadMode": "adaptive",              # off / speech / adaptive（兼容弹唱伴奏底噪）
    "contextBiasing": True,             # Qwen3-ASR 动态喂入当前窗口文稿/歌词上下文偏置
    "filterNonSpeechEvents": True,      # SenseVoice 过滤纯伴奏/掌声/笑声引发的短幻听误触

    # 提词语音与单耳耳返（100% 兼容 64/32 位所有 NVDA 语音库）
    "promptVoice": "",                  # 格式: synth|voice_id，空则跟随当前或系统可用
    "promptRate": 58,
    "promptPitch": 50,
    "promptVolume": 100,
    "promptVoiceYue": "",
    "promptRateYue": 56,
    "promptPitchYue": 50,
    "promptVolumeYue": 100,
    "promptOutputDevice": "default",    # 独立输出设备（默认跟随 NVDA 或指定耳机/副声卡）
    "promptEarChannel": "both",         # both / left / right
    "voiceDriverProfiles": "{}",        # JSON：为每种语音接口记住各自参数（音色/语速/语调/音量）

    # 自定义语音命令（按列表逐项勾选启停 + 可选防误触前缀）
    "voiceCommandsEnabled": True,
    "voiceCommandPrefix": "",
    "voiceCommandsAllowWhileFollowing": True,
    "voiceCommands": "{}",
    "voiceCommandsDisabled": "[]",

    # 模型、语言包与运行环境
    "modelDirectory": DEFAULT_MODEL_DIR,
    "languagesDirectory": DEFAULT_LANGUAGES_DIR,
    "recognizerRuntimeDirectory": DEFAULT_RUNTIME_DIR,
    "documentDirectory": "",
    "downloadMirror": "cn_direct",
}

MATCH_CONFIG = {
    "maxRecognizedChars": 72,
    "minChars": 2,
    "searchBehind": 1,
    "searchAheadSpeech": 4,
    "searchAheadSinging": 7,
    "lostAfterResults": 4,
    "recoverAfterResults": 2,
    "nextStartPosition": 0.42,
    "thresholds": {
        "zh": {"similarity": 0.56, "advance": 0.63, "recover": 0.72},
        "yue": {"similarity": 0.53, "advance": 0.60, "recover": 0.69},
    },
    "presetOffsets": {
        "sensitive": -0.06,
        "standard": 0.0,
        "conservative": 0.06,
    },
}

PROMPT_CONFIG = {
    "timing": {
        "very_early": {"prepare": 0.30, "trigger": 0.45},
        "early": {"prepare": 0.42, "trigger": 0.58},
        "standard": {"prepare": 0.56, "trigger": 0.72},
        "late": {"prepare": 0.70, "trigger": 0.84},
    },
    "shortPromptChars": 8,
    "fastLineMaxChars": 10,
    "fastIntervalSeconds": 2.2,
    "speechProtectionSeconds": 0.35,
}

DEFAULT_VOICE_COMMANDS: dict[str, list[str]] = {
    "prev_sentence": ["上一句", "回上一句"],
    "next_sentence": ["下一句", "跳下一句"],
    "repeat_current": ["再读一遍", "重报当前句", "再念一遍"],
    "restart_document": ["从头开始", "回到第一句"],
    "search_song": ["搜索歌曲", "搜歌", "搜索歌词", "找歌词"],
    "sing_search": ["哼唱识别", "唱一句找歌词", "听歌找歌词", "听唱识曲"],
    "play_pause": ["暂停播放"],
    "play_resume": ["继续播放", "恢复播放"],
    "play_stop": ["停止播放", "关闭播放"],
    "play_prev": ["上一首", "换上一首"],
    "play_next": ["下一首", "换下一首", "切歌"],
    "play_rewind": ["快退", "后退十秒"],
    "play_forward": ["快进", "前进十秒"],
    "lang_zh": ["切换到国语", "切换国语", "切换普通话", "普通话模式", "国语模式"],
    "lang_yue": ["切换到粤语", "切换粤语", "粤语模式", "切换广东话"],
    "lang_auto": ["自动语言", "恢复自动语言", "自动识别语言"],
    "pause": ["暂停提词", "暂停跟随", "提词暂停"],
    "resume": ["继续提词", "恢复跟随", "继续跟随"],
    "stop": ["停止提词", "停止跟随", "结束提词"],
    "cycle_mode": ["切换模式", "切换工作模式"],
}

VOICE_COMMAND_LABELS: list[tuple[str, str]] = [
    ("prev_sentence", "上一句"),
    ("next_sentence", "下一句"),
    ("repeat_current", "再读一遍（重报当前句）"),
    ("restart_document", "从头开始（回到第 1 句）"),
    ("search_song", "搜索歌曲（前缀，后面直接念歌名或歌词）"),
    ("sing_search", "哼唱识别 / 听唱找歌词"),
    ("play_pause", "暂停播放"),
    ("play_resume", "继续播放"),
    ("play_stop", "停止播放"),
    ("play_prev", "上一首"),
    ("play_next", "下一首"),
    ("play_rewind", "快退 10 秒"),
    ("play_forward", "快进 10 秒"),
    ("lang_zh", "切换到国语（普通话）"),
    ("lang_yue", "切换到粤语"),
    ("lang_auto", "切换到自动语言"),
    ("pause", "暂停提词"),
    ("resume", "继续提词"),
    ("stop", "停止提词"),
    ("cycle_mode", "切换工作模式"),
]

# 运行超时与定时器常量
UI_POLL_MS = 100
CLIPBOARD_POLL_MS = 450
PROCESS_START_TIMEOUT_SECONDS = 35.0
PROCESS_STOP_TIMEOUT_SECONDS = 3.0
HEARTBEAT_TIMEOUT_SECONDS = 25.0
MAX_RESTARTS = 1
PREFLIGHT_MODEL_TIMEOUT_SECONDS = 25.0
PREFLIGHT_RECOGNITION_TIMEOUT_SECONDS = 45.0
