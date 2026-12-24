"""Voice Prompter 2.0 自动化自检与回归测试套件。"""
from __future__ import annotations

import array
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ADDON_PKG_PARENT = ROOT / "addon" / "globalPlugins"
sys.path.insert(0, str(ADDON_PKG_PARENT))
sys.path.insert(0, str(ROOT))

from voicePrompter import settings as vp_settings
from voicePrompter.core.document import TimedDocument, extract_remaining_text, normalize_text
from voicePrompter.core.language import LanguageTracker, parse_voice_command
from voicePrompter.core.matcher import HybridMatcher
from voicePrompter.core.phonetics import char_match_score, text_to_pinyin_key
from voicePrompter.core.phonetics_data import char_pinyin
from voicePrompter.core.rate import SpeakingRateFollower, TempoTracker
from voicePrompter.core.scheduler import LookaheadScheduler, SpeechDurationEstimator
from voicePrompter.core.state import AppState, AppStateStore
from voicePrompter.services.clipboard import ClipboardMonitor
from voicePrompter.services.lyrics_cache import LocalLyricsLibrary


def check_phonetics():
    assert char_pinyin("现") == "xian" and char_pinyin("线") == "xian"
    # 同音字得 1.75，平翘舌近音得 1.35，完全同字得 2.0
    assert char_match_score("现", "现") == 2.0
    assert char_match_score("现", "线") == 1.75
    assert char_match_score("知", "资") == 1.35
    assert char_match_score("星", "新") == 1.35
    # 粤语同音字簇
    assert char_match_score("嘅", "既", language="yue") == 1.75
    assert char_match_score("爱", "花") < 0
    assert "xian" in text_to_pinyin_key("现场")


def check_lrc_and_document():
    sample_lrc = """
[ti:后来]
[ar:刘若英]
[00:01.00]作词：施人诚
[00:10.00]后来 我总算学会了 如何去爱
[00:15.50][01:15.50]可惜你 早已远去 消失在人海
[00:26.00]后来 终于在眼泪中明白
"""
    doc = TimedDocument(sample_lrc, mode="singing_accompaniment")
    assert doc.is_timed and doc.title == "后来" and doc.artist == "刘若英"
    assert len(doc) == 4  # 多时间戳展开为 2 句，且过滤掉“作词：”行
    assert abs(doc.utterances[0].start_time - 10.0) < 0.01
    assert abs(doc.utterances[1].start_time - 15.5) < 0.01
    assert abs(doc.utterances[2].start_time - 26.0) < 0.01
    assert abs(doc.utterances[3].start_time - 75.5) < 0.01
    assert doc.index_at_time(12.0) == 0
    assert doc.index_at_time(16.0) == 1
    assert abs(doc.interval_to_next(1) - 10.5) < 0.01


    # 逐标点分句 + 太短分句智能合并测试
    punct_text = "大家好，欢迎来到直播间，今天天气真好，我们一起来唱一首经典老歌，希望大家会喜欢！谢谢！"
    pdoc = TimedDocument(punct_text, mode="speech")
    # “大家好，” (3字) 应向后合并为 “大家好，欢迎来到直播间，”；其余按逗号/感叹号自然切句
    assert len(pdoc) >= 4, f"应按标点切分为多句：{pdoc.utterances}"
    assert pdoc.utterances[0].text.startswith("大家好") and "欢迎来到直播间" in pdoc.utterances[0].text
    assert any("今天天气真好" in u.text for u in pdoc.utterances)
    assert pdoc.utterances[-1].text == "谢谢！"

    # 句内忘词/卡壳后半句精准提取测试
    rem = extract_remaining_text("今天天气真好，我们一起来唱一首经典老歌", 8, overlap_chars=2)
    assert rem.startswith("我们一起来") and rem.endswith("经典老歌"), f"后半句提取错误：{rem}"
    assert extract_remaining_text("你好世界", 10, overlap_chars=2) == ""


def check_hybrid_matcher():
    # 1. 长句被去重识别器切为 4 段增量，且带多个同音错字（无需 100% 正确）仍流畅推进！
    doc = TimedDocument("各位亲爱的来宾大家好欢迎来到今天的活动现场。\n接下来有请主持人上台发言。", mode="speech")
    matcher = HybridMatcher()
    d1 = matcher.process(doc, "各位亲爱", "zh", True, "standard", "standard", phonetic=True)
    assert d1.advance_to is None and not d1.lost
    d2 = matcher.process(doc, "的来宾大家", "zh", True, "standard", "standard", phonetic=True)
    assert d2.advance_to is None and not d2.lost
    d3 = matcher.process(doc, "好欢迎来到今", "zh", True, "standard", "standard", phonetic=True)
    assert d3.advance_to is None and not d3.lost
    # 故意写同音错字 “天德活东线场”
    d4 = matcher.process(doc, "天德活东线场", "zh", True, "standard", "standard", phonetic=True)
    assert d4.advance_to == 1, f"同音错字长句增量应正常推进：{d4}"

    # 2. 弹唱模式（singing_live）+ 极早档（very_early）：唱到一半带同音错字也能提前报下一句！
    song = TimedDocument("后来我总算学会了如何去爱\n可惜你早已远去消失在人海", mode="singing_live")
    matcher.reset()
    early = matcher.process(song, "后来我总算学汇了", "zh", True, "very_early", "standard", phonetic=True)
    assert early.advance_to == 1, f"弹唱极早档应提前触发下一句：{early}"


    # 3. 独立短句（<=5 字）快速触发下一句，且长句记录精确 matched_end 供卡壳续词使用
    short_doc = TimedDocument("谢谢！\n下面进入下一首歌曲。", mode="speech")
    matcher.reset()
    sd = matcher.process(short_doc, "谢谢", "zh", False, "standard", "standard", phonetic=True)
    assert sd.advance_to == 1, f"独立短句应高置信度快速推进：{sd}"

    long_doc = TimedDocument("今天天气真好我们一起来唱一首经典老歌。\n下一句。", mode="speech")
    matcher.reset()
    ld = matcher.process(long_doc, "今天天气真好我们", "zh", True, "standard", "standard", phonetic=True)
    assert ld.advance_to is None and ld.evidence is not None and ld.evidence.matched_end >= 8
    assert matcher.best_matched_end >= 8


def check_lookahead_scheduler():
    lrc = """
[ti:测试曲]
[00:10.00]第一句在前奏结束后开唱
[00:12.00]紧接着的快歌第二句字数特别多用来测试自动短提示
[00:25.00]经过十三秒长间奏后的第三句
"""
    doc = TimedDocument(lrc, mode="singing_accompaniment")
    est = SpeechDurationEstimator()
    est.observe("测试一下当前语音的实际朗读速度", "oneCore|zh", 60, 2.2)
    sched = LookaheadScheduler(est)

    # 前奏 5 秒时，距离第 0 句（10s）还有 5s，暂不报词（默认最长提前 5s，按字数约提前 3.2s）
    sched.sync_media_timeline(5.0, True, now=100.0)
    assert sched.poll(doc, 100.0, voice_id="oneCore|zh", rate=60) == []

    # 到了 7.5 秒（距离 10.0s 还有 2.5s）：必须在开唱前提前念出第 0 句！
    acts = sched.poll(doc, 102.5, voice_id="oneCore|zh", rate=60)
    assert any(a.kind == "prompt" and a.sentence_index == 0 for a in acts), f"前奏应提前报第 0 句：{acts}"

    # 到了 9.2 秒（开唱前 0.8s）：长前奏触发轻提示音！
    acts_beep = sched.poll(doc, 104.2, voice_id="oneCore|zh", rate=60)
    assert any(a.kind == "beep" and a.sentence_index == 0 for a in acts_beep), f"前奏应触发提示音：{acts_beep}"

    # 到了 10.2 秒：同步第 0 句，且第 1 句在 12.0s（间隔仅 2 秒），应自动切换为短提示！
    acts_fast = sched.poll(doc, 105.2, voice_id="oneCore|zh", rate=60, length_mode="auto")
    prompt_1 = next((a for a in acts_fast if a.kind == "prompt" and a.sentence_index == 1), None)
    assert prompt_1 is not None and prompt_1.short, f"快歌紧接句应自动缩短提词：{acts_fast}"

    # 弹唱模式（singing_live）：ASR 校准第 1 句后，遇到 13 秒长间奏也会提前报第 2 句！
    doc_live = TimedDocument(lrc, mode="singing_live")
    sched_live = LookaheadScheduler()
    sched_live.calibrate_from_asr(doc_live, 0, now=200.0)
    sched_live.calibrate_from_asr(doc_live, 1, now=202.0)  # tempo ratio = 1.0
    # 模拟经过 11 秒间奏，距离第 2 句（25s）还剩 2 秒
    acts_live = sched_live.poll(doc_live, 213.0, voice_id="oneCore|zh", rate=60)
    assert any(a.kind == "prompt" and a.sentence_index == 2 for a in acts_live), f"弹唱长间奏应自动提前报下一段：{acts_live}"

    # 伴奏前奏时差自动锁偏移 + 手动 ±0.5s 微调测试
    sched_off = LookaheadScheduler()
    sched_off.sync_media_timeline(6.0, True, now=300.0)
    locked = sched_off.lock_offset_from_asr(doc, 0, media_position=6.0)  # 原曲 10s 开唱，伴奏 6s 就开唱 -> 偏移 +4.0s
    assert locked == 4.0 and abs(sched_off.current_song_time(300.0) - 10.0) < 0.01
    assert sched_off.nudge_offset(0.5) == 4.5

    # ACRCloud 签名、WAV 打包与 music/humming 解析测试
    import numpy as np
    from sidecar.acrcloud import build_acr_signature, parse_acr_response, pcm_float32_to_wav_bytes
    sig = build_acr_signature("demo_key", "demo_secret", "1700000000")
    assert len(sig) == 28 and sig.endswith("=")
    wav_bytes = pcm_float32_to_wav_bytes(np.zeros(16000, dtype=np.float32), 16000)
    assert wav_bytes[:4] == b"RIFF" and b"WAVE" in wav_bytes[:16]
    parsed = parse_acr_response({
        "status": {"code": 0, "msg": "Success"},
        "metadata": {
            "humming": [{"title": "后来", "artists": [{"name": "刘若英"}], "score": 0.88, "duration_ms": 341000}],
            "music": [{"title": "后来", "artists": [{"name": "刘若英"}], "score": 96, "duration_ms": 341000, "play_offset_ms": 14500}],
        },
    })
    assert len(parsed) == 1 and parsed[0].match_type == "music" and parsed[0].play_offset_seconds == 14.5


def check_state_and_menu_sync():
    # 纯函数校验菜单视图逻辑，不依赖 wx 实例！
    import importlib.util
    menu_src = (ADDON_PKG_PARENT / "voicePrompter" / "ui" / "menu.py").read_text(encoding="utf-8")
    assert "sysTrayIcon.Bind(wx.EVT_MENU_OPEN, self._on_menu_open)" in menu_src
    assert ".Destroy(" not in menu_src and ".Remove(" not in menu_src

    store = AppStateStore()
    seen = []
    store.subscribe(lambda prev, cur: seen.append((prev.run_state, cur.run_state)))
    store.update(run_state="loading", microphone_status="loading", has_document=True, sentence_count=10)
    assert store.state.can_pause is False
    assert store.state.can_capture_clipboard is False
    assert store.state.can_restore_session is False
    assert store.state.can_open_recognition_center is False

    store.update(run_state="following", microphone_status="capturing")
    assert store.state.can_pause is True
    assert store.state.is_capturing is True

    store.update(run_state="stopped", microphone_status="released")
    assert store.state.can_capture_clipboard is True
    assert store.state.can_restore_session is True
    assert store.state.can_open_recognition_center is True
    assert seen == [("stopped", "loading"), ("loading", "following"), ("following", "stopped")]


def check_local_lyrics_cache():
    tmp = Path(tempfile.mkdtemp(prefix="vp2-lyrics-test-"))
    try:
        lib = LocalLyricsLibrary(str(tmp))
        lrc = "[00:10.00]后来我总算学会了如何去爱\n[00:16.00]可惜你早已远去消失在人海\n"
        saved = lib.save_song("后来", "刘若英", lrc, source="lrclib")
        assert saved.is_file() and saved.suffix == ".lrc"
        # 用带同音错字的清唱片段离线秒查！
        hits = lib.search("我总算学汇了如和去爱", limit=3, language="zh")
        assert hits and hits[0].title == "后来" and hits[0].has_lrc, f"本地音素搜歌失败：{hits}"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_voice_commands_and_rate():
    # 默认自定义语音命令测试（上一句/下一句/再读一遍/从头开始/搜索歌曲/哼唱识别/切换语种）
    assert parse_voice_command("切换粤语", following=True) == ("language", "yue")
    assert parse_voice_command("切换到国语", following=True) == ("language", "zh")
    assert parse_voice_command("唱一句找歌词", following=False) == ("control", "sing_search")
    assert parse_voice_command("哼唱识别", following=True) == ("control", "sing_search")
    assert parse_voice_command("上一句", following=True) == ("control", "prev_sentence")
    assert parse_voice_command("下一句", following=True) == ("control", "next_sentence")
    assert parse_voice_command("再读一遍", following=True) == ("control", "repeat_current")
    assert parse_voice_command("从头开始", following=True) == ("control", "restart_document")
    assert parse_voice_command("第2个", following=False, has_candidates=True) == ("pick_candidate", "2")
    assert parse_voice_command("搜歌后来", following=False) == ("search_query", "后来")
    assert parse_voice_command("搜索歌曲稻香", following=True) == ("search_query", "稻香")

    # 直播防误触前缀 + 用户自定义短关键字 + 留空禁用命令
    custom_cmds = {"next_sentence": ["过下一条"], "prev_sentence": [], "search_song": ["点歌"]}
    assert parse_voice_command("过下一条", following=True, commands=custom_cmds, prefix="小提") is None
    assert parse_voice_command("小提过下一条", following=True, commands=custom_cmds, prefix="小提") == ("control", "next_sentence")
    assert parse_voice_command("上一句", following=True, commands=custom_cmds) is None
    assert parse_voice_command("小提点歌青花瓷", following=True, commands=custom_cmds, prefix="小提") == ("search_query", "青花瓷")
    assert parse_voice_command("下一句", following=True, enabled=False) is None

    # 已去除自动语言锁定检测：observe() 不再自动锁定
    lt = LanguageTracker("auto")
    assert not lt.observe("yue")
    assert not lt.observe("yue") and not lt.locked and lt.mode == "auto" and lt.status() == "自动识别"
    lt.set_manual("yue")
    assert lt.locked and lt.language == "yue" and lt.mode == "yue"

    # 每种语音接口参数记忆测试
    vp_settings.reset_fallback()
    pmap = {}
    vp_settings.set_voice_driver_profile_in_map(pmap, "NewAISound", voice="xiaoyan", rate=55, pitch=33, volume=100, lang="zh")
    vp_settings.set_voice_driver_profile_in_map(pmap, "sapi4_32", voice="v1", rate=19, pitch=27, volume=22, lang="zh")
    vp_settings.save_voice_driver_profiles(pmap)
    p1 = vp_settings.get_voice_driver_profile("NewAISound", lang="zh")
    p2 = vp_settings.get_voice_driver_profile("sapi4_32", lang="zh")
    assert p1 and p1["rate"] == 55 and p1["pitch"] == 33
    assert p2 and p2["rate"] == 19 and p2["volume"] == 22

    # 剪贴板监视器空基线与防吞首次复制测试
    clip_events = []
    seq = [1]
    clip = [""]
    cm = ClipboardMonitor(
        timer=None,
        on_text=lambda t: clip_events.append(("text", t)),
        on_ignored=lambda: clip_events.append(("ignored", "")),
        on_toggle=lambda e: clip_events.append(("toggle", e)),
        seq_getter=lambda: seq[0],
    )
    cm.set_enabled(True, getter=lambda: (_ for _ in ()).throw(OSError("empty")))
    seq[0] += 1
    clip[0] = "你好，测试剪贴板监视。"
    cm.poll(lambda: clip[0], busy=False)
    assert ("text", "你好，测试剪贴板监视。") in clip_events

    # MPC-HC 原生解析与亚秒插值测试
    from sidecar.smtc_sync import MpcHcInterpolator, parse_mpchc_status_playing, parse_mpchc_time_text
    assert parse_mpchc_time_text("00:35 / 04:08") == (35.0, 248.0, False)
    assert parse_mpchc_time_text("01:02:03.500 / 01:10:00.000") == (3723.5, 4200.0, True)
    assert parse_mpchc_status_playing("正在播放\u2001[FLAC 2.0]") is True
    assert parse_mpchc_status_playing("已暂停\u2001[FLAC 2.0]") is False
    interp = MpcHcInterpolator()
    s1 = interp.refine({"position": 20.0, "duration": 240.0, "playing": True, "title": "测试", "subsecond": False}, 100.0)
    s2 = interp.refine({"position": 20.0, "duration": 240.0, "playing": True, "title": "测试", "subsecond": False}, 100.4)
    assert s2["position"] > s1["position"] and abs(s2["position"] - 20.4) < 0.05

    rf = SpeakingRateFollower()
    rf.note(0, 10, 0.0, 1.0, False, False)
    cps = rf.note(0, 10, 0.8, 2.0, False, False)
    assert cps is not None and cps > 7.0
    assert rf.next_rate(50, True, "speech") > 50


def check_vad_and_sidecar_protocol():
    import numpy as np
    from sidecar.vad import AdaptiveVAD, NeuralVAD, create_vad, normalize_gain_for_asr, prepare_singing_clip_for_asr
    vad = AdaptiveVAD(16000, mode="adaptive")
    silence = np.zeros(8000, dtype=np.float32)
    assert not vad.is_voice_active(silence)
    t = np.arange(8000, dtype=np.float32) / 16000.0
    # 模拟专业低增益声卡（如 RME Fireface UCX，RMS 仅约 0.005）也必须稳定检出并自动增益归一化！
    quiet_voice = (0.006 * np.sin(2 * np.pi * 600.0 * t) + 0.003 * np.sin(2 * np.pi * 1200.0 * t)).astype(np.float32)
    assert vad.is_voice_active(quiet_voice), "低电平专业声卡人声应被 AdaptiveVAD 检出"
    # 神经网络 VAD 缺失模型时必须无缝回退到 AdaptiveVAD，且仍能检出人声
    fb_vad = create_vad(16000, mode="neural", model_dir=str(ROOT / ".nonexistent_vad_dir"))
    assert isinstance(fb_vad, AdaptiveVAD) and fb_vad.is_voice_active(quiet_voice)
    nv_missing = NeuralVAD(ROOT / ".nonexistent_vad_dir" / "silero_vad_v5.onnx")
    assert nv_missing.using_neural is False and nv_missing.is_voice_active(quiet_voice)
    boosted = normalize_gain_for_asr(quiet_voice)
    assert float(np.max(np.abs(boosted))) > 0.10, "低电平音频应自动增益归一化"
    # 听唱前后长静音裁剪：2s静音 + 0.5s声音 + 2.5s静音 -> 裁剪后应大幅缩短并保留有效人声
    padded = np.concatenate([np.zeros(32000, dtype=np.float32), quiet_voice, np.zeros(40000, dtype=np.float32)])
    trimmed = prepare_singing_clip_for_asr(padded, 16000)
    assert trimmed.size < padded.size * 0.6 and float(np.max(np.abs(trimmed))) > 0.20

    # 真实启动 sidecar/main.py 做一轮 JSON-RPC 握手与退出自检
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "sidecar" / "main.py"), "--mode", "serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        ready = json.loads(proc.stdout.readline().decode("utf-8"))
        assert ready.get("type") == "ready"
        proc.stdin.write(b'{"type":"checkRuntime","requestId":1}\n')
        proc.stdin.flush()
        got_rt = False
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            line = proc.stdout.readline().decode("utf-8")
            if not line:
                break
            evt = json.loads(line)
            if evt.get("type") == "runtimeStatus":
                assert evt["status"]["pythonBits"] == 64
                got_rt = True
                break
        assert got_rt, "Sidecar 未返回 runtimeStatus"
        # 回归测试：中文 UTF-8 命令（如 searchLyrics）必须由 sidecar 按 UTF-8 正确收发，绝不因 Windows GBK 编码触发代理字符崩溃。
        zh_cmd = json.dumps({"type": "searchLyrics", "requestId": 2, "query": "后来我总算学会了如何去爱", "limit": 2}, ensure_ascii=False).encode("utf-8") + b"\n"
        proc.stdin.write(zh_cmd)
        proc.stdin.flush()
        got_lrc = False
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            line = proc.stdout.readline().decode("utf-8")
            if not line:
                break
            evt = json.loads(line)
            if evt.get("type") == "lyricsSearchResult" and evt.get("requestId") == 2:
                assert evt.get("query") == "后来我总算学会了如何去爱", f"中文 query 乱码：{evt}"
                got_lrc = True
                break
        assert got_lrc, "Sidecar 未返回中文 searchLyrics 结果"
        proc.stdin.write(b'{"type":"shutdown"}\n')
        proc.stdin.flush()
        assert proc.wait(timeout=5) == 0
    finally:
        if proc.poll() is None:
            proc.terminate()


def check_voice_host_ear_routing():
    sys.path.insert(0, str(ROOT / "voiceHost"))
    import host as vh_mod

    # 1. 单声道 PCM -> 左耳 [s, 0] / 右耳 [0, s]
    mono = array.array("h", [1000, -2000, 3000]).tobytes()
    left = array.array("h")
    left.frombytes(vh_mod.route_pcm16_ear_channel(mono, 1, "left"))
    assert list(left) == [1000, 0, -2000, 0, 3000, 0]

    right = array.array("h")
    right.frombytes(vh_mod.route_pcm16_ear_channel(mono, 1, "right"))
    assert list(right) == [0, 1000, 0, -2000, 0, 3000]

    # 2. 双声道 PCM -> 右耳静音
    stereo = array.array("h", [500, 600, -700, -800]).tobytes()
    stereo_left = array.array("h")
    stereo_left.frombytes(vh_mod.route_pcm16_ear_channel(stereo, 2, "left"))
    assert list(stereo_left) == [500, 0, -700, 0]

    # 3. 柔和进唱提示音单耳校验
    beep_r = array.array("h")
    beep_r.frombytes(vh_mod.generate_cue_beep_pcm16(ear_channel="right"))
    assert all(s == 0 for s in beep_r[0::2]) and any(s != 0 for s in beep_r[1::2])

    # 4. VoiceHost 单元测试（含切音色重读 supportedSettings + cancel 清理尾音 + silence）
    class DummySetting:
        def __init__(self, ident):
            self.id = ident

    class DummySynth:
        def __init__(self):
            self._voice = "v1"
            self.supportedSettings = [DummySetting("voice"), DummySetting("rate"), DummySetting("pitch")]
            self.rate = 50
            self.cancelled = 0

        @property
        def voice(self):
            return self._voice

        @voice.setter
        def voice(self, val):
            self._voice = val
            self.supportedSettings = [DummySetting("voice"), DummySetting("rate")]

        def speak(self, seq):
            pass

        def cancel(self):
            self.cancelled += 1

    class DummyProto:
        def __init__(self):
            self.sent = []
        def send(self, msg):
            self.sent.append(msg)

    class DummyRT:
        ear_state = vh_mod.EarChannelState("left")
        class commands:
            class IndexCommand:
                def __init__(self, i):
                    self.index = i
        def play_beep(self, **kw):
            return True

    proto = DummyProto()
    vh = vh_mod.VoiceHost(DummyRT(), "silence", proto)
    vh.instance = DummySynth()
    vh.speak({"id": 1, "text": "测试", "voice": "v2", "rate": 65, "pitch": 70})
    started = next(m for m in proto.sent if m["type"] == "started")
    assert "pitch" in started["unsupported"] and vh.instance.rate == 65
    assert any(m["type"] == "finished" and m["id"] == 1 for m in proto.sent)
    vh.cancel({"id": 1})
    assert vh.instance.cancelled == 1


def check_phase2_language_packs_and_mixed_en():
    from voicePrompter.core.document import spoken_unit_count
    from voicePrompter.core.language_packs import LanguagePack, LanguagePackRegistry
    from voicePrompter.core.phonetics import sync_custom_language_packs
    from sidecar import asr as asr_mod

    # 1. 国语/粤语默认允许混英语：字面+近音匹配与发音节拍估算
    assert spoken_unit_count("Because I love you 爱着你") < 12.0  # 英文按单词音节估算而非 20 个汉字
    doc_mix = TimedDocument("Baby 我真系好挂住你 love you forever\n下一句准备接唱", mode="singing_live")
    m = HybridMatcher()
    # 故意把 baby 唱成 babe、love 唱成 luv、挂住带粤语同音错字
    dec = m.process(doc_mix, "babe我真系好挂住你 luv you forever", "yue", True, "standard", "standard", phonetic=True)
    assert dec.advance_to == 1, f"粤语混英语近音匹配应流畅推进：{dec}"

    # 2. 默认语言仅内置 zh/yue，且自动模式不再触发自动锁定
    tmp = Path(tempfile.mkdtemp(prefix="vp2-langpack-test-"))
    try:
        reg = LanguagePackRegistry(tmp)
        assert list(reg.language_choices().keys()) == ["auto", "zh", "yue"]
        lt = LanguageTracker("auto", registry=reg)
        assert lt.observe("en") is False and not lt.locked
        assert lt.observe("yue") is False
        assert lt.observe("yue") is False and not lt.locked and lt.mode == "auto"

        # 3. 新增扩展语言（模板 + 自定义同音字表 + 音素映射配套文件 + 专属语音 + 导出/导入闭环）
        ja_pack = reg.create_from_template("ja")
        assert ja_pack.code == "ja" and ja_pack.fold_katakana is True
        assert (tmp / "ja" / "language.json").is_file() and (tmp / "ja" / "homophones.txt").is_file()

        # 附加自定义音素映射配套文件（如 漢字 -> かんじ）
        pmap_src = tmp / "my_ja_phonetic.tsv"
        pmap_src.write_text("桜\tさくら\n櫻\tさくら\n", encoding="utf-8")
        ja_pack.voice_identifier = "oneCore|ja-JP"
        ja_pack.voice_rate = 62
        ja_pack = reg.save_pack(ja_pack, phonetic_source=pmap_src)
        assert ja_pack.phonetic_map.get("桜") == "さくら" and ja_pack.phonetic_map.get("櫻") == "さくら"

        # 同步到音素引擎：验证片假名折叠、同音配套表与音素映射配套表生效！
        sync_custom_language_packs(reg.reload())
        assert char_match_score("ア", "あ", language="ja") == 2.0
        assert char_match_score("は", "わ", language="ja") == 1.75
        assert char_match_score("桜", "櫻", language="ja") == 1.75
        assert parse_voice_command("切换日语", following=True, registry=reg) == ("language", "ja")
        assert "ja" in reg.language_choices()

        # 韩文谚文初/中声母容错验证
        assert char_match_score("한", "하", language="ko") >= 1.5

        # 导出 .zip -> 删除 -> 再导入，校验全部配套文件完整还原
        zip_out = tmp / "ja-pack.zip"
        reg.export_pack("ja", zip_out)
        assert zip_out.is_file()
        assert reg.delete_pack("ja") is True and reg.get("ja") is None
        reimported = reg.import_pack(zip_out)
        assert reimported.code == "ja" and reimported.voice_identifier == "oneCore|ja-JP"
        assert reimported.phonetic_map.get("桜") == "さくら" and len(reimported.equiv_groups) >= 3

        # Sidecar 端自定义语言别名归一化与中英混读 Qwen 自动语言放开校验
        profiles = reg.sidecar_profiles()
        assert asr_mod.normalize_language("Japanese", "auto", profiles=profiles) == "ja"
        assert asr_mod.normalize_language("jpn", "auto", profiles=profiles) == "ja"
        # 恢复全局空自定义语言状态，防止污染其他测试
        sync_custom_language_packs({})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def check_phase4_forced_aligner():
    from sidecar.aligner import (
        build_enhanced_lrc,
        build_lrc_from_line_times,
        build_srt,
        build_vtt,
        clean_lyric_lines,
        format_lrc_timestamp,
        map_aligned_items_to_aligned_lines,
        map_aligned_items_to_lines,
        resolve_aligner_language,
    )

    assert format_lrc_timestamp(0.0) == "[00:00.00]"
    assert format_lrc_timestamp(65.432) == "[01:05.43]"
    assert resolve_aligner_language("zh") == "Chinese"
    assert resolve_aligner_language("yue") == "Cantonese"
    assert resolve_aligner_language("ja", {"ja": {"aligner": "Japanese"}}) == "Japanese"

    raw = "[00:01.00]<00:01.00>后来 我总算学会了如何去爱<00:08.00>\n\nBaby 可惜你早已远去\n后来 我总算学会了如何去爱\n"
    lines = clean_lyric_lines(raw)
    assert len(lines) == 3

    # 模拟逐字/词时间戳（含 8 秒长拖音句 + 仅 1 秒真呼吸间隔 + 20 秒真长间奏 + 重复副歌）
    fake_items = [
        ("后来", 10.0, 12.0), ("我总算学会了", 12.1, 15.0), ("如何去爱", 15.1, 18.0),
        ("Baby", 19.0, 19.7), ("可惜你", 19.8, 21.0), ("早已远去", 21.1, 22.5),
        ("后来", 42.0, 43.1), ("我总算学会了", 43.2, 45.0), ("如何去爱", 45.1, 47.0),
    ]
    aligned = map_aligned_items_to_aligned_lines(lines, fake_items, total_duration=55.0)
    mapped = map_aligned_items_to_lines(lines, fake_items, total_duration=55.0)
    assert len(aligned) == 3 and len(mapped) == 3
    assert abs(aligned[0].start_time - 10.0) < 0.05 and abs(aligned[0].end_time - 18.0) < 0.05
    assert abs(aligned[1].start_time - 19.0) < 0.05 and abs(aligned[1].end_time - 22.5) < 0.05
    assert abs(aligned[2].start_time - 42.0) < 0.05, f"重复副歌必须单调对齐到第二次出现的时间：{aligned}"

    # 1. 标准 LRC 回环解析
    lrc = build_lrc_from_line_times(mapped, title="后来", artist="刘若英")
    doc_std = TimedDocument(lrc, mode="singing_accompaniment")
    assert doc_std.is_timed and len(doc_std) == 3 and doc_std.title == "后来"
    assert doc_std.utterances[0].has_exact_end is False

    # 2. 增强逐字 LRC：验证读屏文本不含 `<mm:ss.xx>`、保留精确 `end_time`，且能区分“8秒长唱句”与“真长间奏”！
    enh_lrc = build_enhanced_lrc(aligned, title="后来", artist="刘若英")
    assert "<00:10.00>" in enh_lrc and "<00:18.00>" in enh_lrc
    doc_enh = TimedDocument(enh_lrc, mode="singing_accompaniment")
    assert doc_enh.is_timed and len(doc_enh) == 3
    assert "<" not in doc_enh.utterances[0].text and "后来" in doc_enh.utterances[0].text
    assert doc_enh.utterances[0].has_exact_end is True and abs((doc_enh.utterances[0].end_time or 0.0) - 18.0) < 0.05
    # 第 0 句唱了 8 秒（10s~18s），第 1 句 19s 开唱：真实呼吸间隙仅 1.0s（绝不是 9s 假间奏！）
    assert abs((doc_enh.gap_before(1) or 0.0) - 1.0) < 0.05
    # 第 1 句 22.5s 唱完，第 2 句 42.0s 开唱：真实间奏 19.5s！
    assert abs((doc_enh.gap_before(2) or 0.0) - 19.5) < 0.05

    # 验证调度器：18.3s（距第 1 句 19.0s 剩 0.7s）因真实空隙仅 1.0s < 7.0s，绝不误触发间奏提示音，且自动用短提示！
    sched_enh = LookaheadScheduler()
    sched_enh.sync_media_timeline(18.3, True, now=500.0)
    acts_tight = sched_enh.poll(doc_enh, 500.0, voice_id="oneCore|zh", rate=60, length_mode="auto", interlude_threshold=7.0)
    assert not any(a.kind == "beep" and a.sentence_index == 1 for a in acts_tight), f"长拖音后紧接句不应误发间奏提示音：{acts_tight}"
    prompt_tight = next((a for a in acts_tight if a.kind == "prompt" and a.sentence_index == 1), None)
    assert prompt_tight is not None and prompt_tight.short is True, f"紧接句应按真实 1s 呼吸间隙自动缩短提词：{acts_tight}"

    # 41.3s（距第 2 句 42.0s 剩 0.7s）真实间奏 19.5s >= 7.0s，必须正常触发进唱提示音！
    sched_enh.sync_media_timeline(41.3, True, now=523.0)
    acts_interlude = sched_enh.poll(doc_enh, 523.0, voice_id="oneCore|zh", rate=60, length_mode="auto", interlude_threshold=7.0)
    assert any(a.kind == "beep" and a.sentence_index == 2 for a in acts_interlude), f"真实 19.5s 间奏应触发进唱提示音：{acts_interlude}"

    # 3. SRT & WebVTT 导出与 TimedDocument 原生载入解析（自带 exact end_time）
    srt_text = build_srt(aligned)
    vtt_text = build_vtt(aligned)
    assert "00:00:10,000 --> 00:00:18,000" in srt_text
    assert vtt_text.startswith("WEBVTT") and "00:00:10.000 --> 00:00:18.000" in vtt_text
    doc_srt = TimedDocument(srt_text, mode="singing_accompaniment")
    doc_vtt = TimedDocument(vtt_text, mode="singing_accompaniment")
    assert doc_srt.is_timed and len(doc_srt) == 3 and doc_srt.utterances[0].has_exact_end is True
    assert doc_vtt.is_timed and len(doc_vtt) == 3 and abs((doc_vtt.gap_before(1) or 0.0) - 1.0) < 0.05


def check_exit_safety_guards():
    ctrl_src = (ADDON_PKG_PARENT / "voicePrompter" / "app" / "controller.py").read_text(encoding="utf-8")
    assert "Remove(" not in ctrl_src and ".Destroy(" not in ctrl_src
    assert "self.menu_view.detach()" in ctrl_src
    # 回归守卫：非模态对话框的 _on_close 必须直接 Destroy()，无 wx.SpinCtrlDouble，且多行框防短换行。
    for dlg_name in ("settings_dialog.py", "recognition_center.py", "song_search_dialog.py", "language_packs_dialog.py", "align_dialog.py"):
        dlg_src = (ADDON_PKG_PARENT / "voicePrompter" / "ui" / dlg_name).read_text(encoding="utf-8")
        assert "self.Destroy()" in dlg_src, f"{dlg_name} 缺少 self.Destroy()"
        assert "wx.ID_CANCEL" not in dlg_src and "wx.ID_CLOSE" not in dlg_src, f"{dlg_name} 不应使用会触发 OnCloseWindow 循环的按钮 ID"
        assert "wx.SpinCtrlDouble" not in dlg_src, f"{dlg_name} 不应使用 NVDA 难以朗读标签的 wx.SpinCtrlDouble"
        assert "SetName(" in dlg_src or "addLabeledControl" in dlg_src, f"{dlg_name} 必须设置无障碍名称"
    rc_src = (ADDON_PKG_PARENT / "voicePrompter" / "ui" / "recognition_center.py").read_text(encoding="utf-8")
    assert "CustomCheckListBox" in rc_src and "wx.CheckListBox(" not in rc_src and "event.Skip()" in rc_src
    assert "wx.TE_DONTWRAP" in rc_src and "start_smart_deploy" in rc_src
    assert "wx.Gauge" in rc_src and "PopupMenu(" in rc_src and "EVT_CONTEXT_MENU" in rc_src
    assert "确认智能部署清单" in rc_src and "Check(i, False)" in rc_src
    assert rc_src.index("self.runtime_dir_ctrl =") < rc_src.index("self.model_dir_ctrl ="), "运行环境目录必须放在模型目录之前"
    assert "_build_runtime_page" not in rc_src, "模型与运行环境必须合并为单个智能部署页面"
    assert "modelDirectory" in rc_src and "recognizerRuntimeDirectory" in rc_src
    st_src = (ADDON_PKG_PARENT / "voicePrompter" / "ui" / "settings_dialog.py").read_text(encoding="utf-8")
    assert "model_dir_ctrl" not in st_src and "runtime_dir_ctrl" not in st_src, "目录设置应已迁移到模型与环境智能部署页"
    ss_src = (ADDON_PKG_PARENT / "voicePrompter" / "ui" / "song_search_dialog.py").read_text(encoding="utf-8")
    assert "wx.TE_DONTWRAP" in ss_src, "搜歌预览编辑框应防短换行"
    # 回归守卫：语音宿主缓存已应用属性，避免重复 COM 调用拖慢响应。
    host_src = (ROOT / "voiceHost" / "host.py").read_text(encoding="utf-8")
    assert "_applied_cache" in host_src and "earChannel" in host_src
    voice_src = (ADDON_PKG_PARENT / "voicePrompter" / "services" / "voice.py").read_text(encoding="utf-8")
    assert "speak_if_ready" in voice_src and "start_async" in voice_src


def check_phase1_asr_enhancements():
    import numpy as np
    from sidecar import asr as asr_mod

    # 1. SenseVoice 富文本事件解析与非人声短幻听门控（长歌词放行，纯 BGM/掌声短噪音拦截）
    assert asr_mod.parse_sensevoice_event("<|BGM|>", "") == "bgm"
    assert asr_mod.parse_sensevoice_event("", "<|zh|><|NEUTRAL|><|Applause|>啪") == "applause"
    assert asr_mod.parse_sensevoice_emotion("", "<|zh|><|HAPPY|><|Speech|>好") == "happy"
    assert asr_mod.is_non_speech_hallucination(asr_mod.RecognitionResult("啊", "zh", event="bgm")) is True
    assert asr_mod.is_non_speech_hallucination(asr_mod.RecognitionResult("后来我总算学会了", "zh", event="bgm")) is False
    assert asr_mod.is_non_speech_hallucination(asr_mod.RecognitionResult("好", "zh", event="speech")) is False

    # 3. FireRedASR 自动语言不再硬编码 "zh"，且 >55s 长音频自动安全分片
    fake_fr = asr_mod.FireRedASR.__new__(asr_mod.FireRedASR)
    fake_fr._lock = threading.Lock()
    fake_fr._closed = False
    chunks_seen = []

    class DummyRec:
        def create_stream(self):
            class S:
                result = type("R", (), {"text": "片段"})()
                def accept_waveform(self, sr, wav):
                    chunks_seen.append(len(wav))
            return S()
        def decode_stream(self, s):
            pass

    fake_fr._recognizer = DummyRec()
    res_auto = fake_fr.transcribe(np.zeros(16000 * 2, dtype=np.float32), language="auto")
    assert res_auto.language == "unknown", f"FireRedASR auto 模式不应硬编码 zh：{res_auto}"
    res_yue = fake_fr.transcribe(np.zeros(16000 * 2, dtype=np.float32), language="yue")
    assert res_yue.language == "yue"
    chunks_seen.clear()
    res_long = fake_fr.transcribe(np.zeros(int(16000 * 70), dtype=np.float32), language="auto")
    assert len(chunks_seen) == 2 and all(c <= int(16000 * asr_mod.MAX_FIRERED_SECONDS) for c in chunks_seen)
    assert res_long.text == "片段 片段"

    # 4. QwenASR 动态上下文透传
    captured_kwargs = {}

    class DummyQwenModel:
        def transcribe(self, **kwargs):
            captured_kwargs.update(kwargs)
            return [type("Out", (), {"text": "后来我总算学会了", "language": "Chinese"})()]

    fake_qwen = asr_mod.QwenASR.__new__(asr_mod.QwenASR)
    fake_qwen._lock = threading.Lock()
    fake_qwen._closed = False
    fake_qwen._model = DummyQwenModel()
    q_res = fake_qwen.transcribe(np.zeros(16000, dtype=np.float32), language="zh", context="后来 我总算学会了如何去爱")
    assert q_res.text == "后来我总算学会了" and "如何去爱" in captured_kwargs.get("context", "")


def main() -> int:
    check_phonetics()
    check_lrc_and_document()
    check_hybrid_matcher()
    check_lookahead_scheduler()
    check_state_and_menu_sync()
    check_local_lyrics_cache()
    check_voice_commands_and_rate()
    check_vad_and_sidecar_protocol()
    check_phase1_asr_enhancements()
    check_phase2_language_packs_and_mixed_en()
    check_phase4_forced_aligner()
    check_voice_host_ear_routing()
    check_exit_safety_guards()
    from tests.test_zero_to_deployed import run_all as run_zero_to_deployed
    run_zero_to_deployed()
    print("Voice Prompter 2.0 自动化自检：全部通过！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
