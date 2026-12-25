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
        saved = lib.save_song("后来", "刘若英", lrc, source="lrclib", album="我等你", duration=341.0)
        assert saved.is_file() and saved.suffix == ".lrc"
        lrc_one = "[00:12.00]忍不住化身一条固执的鱼\n[00:18.00]逆着洋流独自游到底\n"
        lib.save_song("默", "那英", lrc_one, source="qqmusic", album="默", duration=325.0)

        listed = {c.title: c for c in lib.list_songs()}
        assert listed["后来"].album == "我等你" and listed["后来"].duration == 341.0
        assert "专辑：我等你" in listed["后来"].display_name and "时长：05:41" in listed["后来"].display_name
        assert listed["默"].album == "默" and listed["默"].duration == 325.0

        # 用带同音错字的清唱片段离线秒查！
        hits = lib.search("我总算学汇了如和去爱", limit=3, language="zh")
        assert hits and hits[0].title == "后来" and hits[0].has_lrc, f"本地音素搜歌失败：{hits}"
        # 歌手在前歌名在后、空格分词、专辑名离线搜歌
        hits_rev = lib.search("刘若英 后来", limit=3, language="zh")
        assert hits_rev and hits_rev[0].title == "后来", f"歌手+歌名离线搜歌失败：{hits_rev}"
        hits_album = lib.search("我等你", limit=3, language="zh")
        assert hits_album and hits_album[0].title == "后来", f"专辑名离线搜歌失败：{hits_album}"
        # 单字歌名离线搜歌，且不因歌词含单字而误命中无关歌曲
        hits_one = lib.search("默", limit=3, language="zh")
        assert hits_one and hits_one[0].title == "默" and len(hits_one) == 1, f"单字歌名离线搜歌失败：{hits_one}"
        hits_lyric_char = lib.search("鱼", limit=3, language="zh")
        assert not hits_lyric_char, f"单字不应误命中歌词正文：{hits_lyric_char}"

        # 在线搜歌支持单字歌名、5 大 LX 平台对齐（不含 lrclib）与防 DJ/试听桥接过滤
        from sidecar.lyrics_service import (
            OnlineSongResult,
            _DEFAULT_SOURCES,
            _build_query_variants,
            _score_full_text_fallback,
            _title_artist_match_score,
            build_lx_music_info,
            is_clean_bridge_candidate,
            normalize_sources,
        )
        assert set(_DEFAULT_SOURCES) == {"qqmusic", "netease", "kugou", "kuwo", "migu"}
        assert "lrclib" not in _DEFAULT_SOURCES
        assert normalize_sources(["咪咕"]) == ["migu"] and normalize_sources(["酷我"]) == ["kuwo"]
        assert build_lx_music_info("kuwo:440613", "稻香", "周杰伦", duration=223.0)[0] == "kw"
        assert build_lx_music_info("migu:60054704974", "稻香", "周杰伦", duration=223.0)[0] == "mg"
        assert _build_query_variants("默") == ["默"], "单字歌名被查询构建器过滤"
        assert _title_artist_match_score("默", "默", "那英", "zh", raw_query="默") == 1.0
        assert _title_artist_match_score("默", "默 (Live)", "那英", "zh", raw_query="默") >= 0.85
        assert _score_full_text_fallback(["默默喜欢你"], "默", "zh", "其他歌") == (0.0, "")
        r = OnlineSongResult(song_id="qqmusic:abc", title="默", artist="那英", source="qqmusic", has_lrc=True, score=1.0, duration=325.0, album="默")
        assert r.to_dict()["album"] == "默" and r.to_dict()["duration"] == 325.0
        # 纯算法防串（零词表硬编码）：结构化限定、任意未请求后缀、30秒试听与时长离群均被拦截，用户显式请求的限定版本正常放行
        good_c = OnlineSongResult("qqmusic:1", "稻香", "周杰伦", "qqmusic", True, 1.0, duration=223.0)
        dj_c = OnlineSongResult("qqmusic:2", "稻香 (DJ版)", "周杰伦", "qqmusic", True, 1.0, duration=223.0)
        remix_c = OnlineSongResult("migu:3", "稻香 (Remix摇滚版)", "周杰伦", "migu", True, 1.0, duration=223.0)
        unseen_c = OnlineSongResult("kuwo:6", "稻香 (任意未见过的自定义后缀)", "周杰伦", "kuwo", True, 1.0, duration=223.0)
        trial_c = OnlineSongResult("kugou:4", "稻香", "周杰伦", "kugou", True, 1.0, duration=38.0)
        wrong_dur_c = OnlineSongResult("netease:5", "稻香", "周杰伦", "netease", True, 1.0, duration=310.0)
        live_c = OnlineSongResult("qqmusic:7", "稻香 (Live)", "周杰伦", "qqmusic", True, 1.0, duration=223.0)
        assert is_clean_bridge_candidate("稻香", "周杰伦", 223.0, good_c) is True
        assert is_clean_bridge_candidate("稻香", "周杰伦", 223.0, dj_c) is False
        assert is_clean_bridge_candidate("稻香", "周杰伦", 223.0, remix_c) is False
        assert is_clean_bridge_candidate("稻香", "周杰伦", 223.0, unseen_c) is False
        assert is_clean_bridge_candidate("稻香", "周杰伦", 223.0, trial_c) is False
        assert is_clean_bridge_candidate("稻香", "周杰伦", 223.0, wrong_dur_c) is False
        assert is_clean_bridge_candidate("稻香 (Live)", "周杰伦", 223.0, live_c) is True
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
    assert parse_voice_command("停止播放", following=True) == ("control", "play_stop")
    assert parse_voice_command("暂停播放", following=True) == ("control", "play_pause")
    assert parse_voice_command("继续播放", following=True) == ("control", "play_resume")
    assert parse_voice_command("上一首", following=True) == ("control", "play_prev")
    assert parse_voice_command("下一首", following=True) == ("control", "play_next")
    assert parse_voice_command("快退", following=True) == ("control", "play_rewind")
    assert parse_voice_command("快进", following=True) == ("control", "play_forward")
    assert parse_voice_command("提前听下一句", following=True) is None

    # 纯算法 LRC 清洗验收：跳过歌名-歌手头行、任意制作人员块、合唱歌手前缀与单独歌手行
    duet_lrc = "\n".join([
        "[ti:珊瑚海]",
        "[ar:周杰伦 / 梁心颐]",
        "[00:00.00]珊瑚海 - 周杰伦/梁心颐",
        "[00:01.00]作词：方文山",
        "[00:02.00]母带工程：某某某",
        "[00:03.00]和声编写：张三",
        "[00:18.00]男：海平面远方开始阴霾",
        "[00:24.00]女：悲伤要怎么平静纯白",
        "[00:29.50]周杰伦",
        "[00:30.00]周杰伦：我的脸上始终挟带",
        "[00:35.00]梁心颐：一抹浅浅的无奈",
        "[00:40.00]合：转身离开 分手说不出来",
        "[00:46.00](男) 海鸟跟鱼相爱",
        "[00:51.00]【合】只是一场意外",
        "[03:55.00]混音室：某录音棚",
    ])
    duet_doc = TimedDocument(duet_lrc, mode="singing_accompaniment", title="珊瑚海", artist="周杰伦 / 梁心颐")
    got_lines = [u.text for u in duet_doc.utterances]
    assert got_lines == [
        "海平面远方开始阴霾",
        "悲伤要怎么平静纯白",
        "我的脸上始终挟带",
        "一抹浅浅的无奈",
        "转身离开 分手说不出来",
        "海鸟跟鱼相爱",
        "只是一场意外",
    ], f"LRC 清洗未去净冗余信息：{got_lines}"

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

    # 每种语音接口参数记忆与随机压测（含带反斜杠的 SAPI5/OneCore 注册表音色 ID、跨语种隔离与磁盘落盘重载）
    import random as _rnd
    vp_settings.reset_fallback()
    prof_tmp = Path(tempfile.mkdtemp(prefix="vp2-vprof-test-"))
    try:
        prof_file = prof_tmp / "voicePrompterV2_voice_profiles.json"
        vp_settings.set_voice_profiles_file_for_test(prof_file)
        drivers_and_voices = {
            "sapi5": [r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\TTS_MS_ZH-CN_HUIHUI_11.0", r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\TTS_MS_EN-US_ZIRA_11.0"],
            "sapi5_32": [r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech\Voices\Tokens\MSTTS_V110_zhCN_KangkangM", ""],
            "sapi4_32": ["Microsoft Mary", "VW Hui (Chinese) 'quoted'"],
            "oneCore": [r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens\MSTTS_V110_zhCN_YaoyaoM", r"HKEY_LOCAL_MACHINE\SOFTWARE\Microsoft\Speech_OneCore\Voices\Tokens\MSTTS_V110_zhHK_TracyM"],
            "espeak": ["cmn", "yue", "en"],
            "NewAISound": ["xiaoyan", "xiaomei"],
            "vocalizer_expressive2": ["Ting-Ting", "Sin-Ji"],
            "ibmtts": ["zh-cn", "en-us"],
            "silence": [""],
        }
        rng = _rnd.Random(20261225)
        expected: dict[tuple[str, str], dict] = {}
        pmap: dict[str, dict] = {}

        # 先验证用户示例场景：sapi5 64位 = 50/80/20，sapi4_32 = 72/35/90
        vp_settings.set_voice_driver_profile_in_map(pmap, "sapi5", voice=drivers_and_voices["sapi5"][0], rate=50, pitch=80, volume=20, lang="zh")
        vp_settings.set_voice_driver_profile_in_map(pmap, "sapi4_32", voice=drivers_and_voices["sapi4_32"][0], rate=72, pitch=35, volume=90, lang="zh")
        vp_settings.save_voice_driver_profiles(pmap)
        assert prof_file.is_file()
        vp_settings.reset_fallback()
        p_s5 = vp_settings.get_voice_driver_profile("sapi5", lang="zh")
        p_s4 = vp_settings.get_voice_driver_profile("sapi4_32", lang="zh")
        assert p_s5 == {"voice": drivers_and_voices["sapi5"][0], "rate": 50, "pitch": 80, "volume": 20}, f"sapi5 保存错误：{p_s5}"
        assert p_s4 == {"voice": drivers_and_voices["sapi4_32"][0], "rate": 72, "pitch": 35, "volume": 90}, f"sapi4_32 保存错误：{p_s4}"

        # 50 轮跨接口、跨语种随机参数压测 + 模拟重启清空内存后从磁盘完整回读
        all_drivers = list(drivers_and_voices.keys())
        for _round in range(50):
            rng.shuffle(all_drivers)
            for lang in ("zh", "yue", "ja"):
                for drv in all_drivers:
                    v = rng.choice(drivers_and_voices[drv])
                    r = rng.randint(0, 100)
                    p = rng.randint(0, 100)
                    vol = rng.randint(0, 100)
                    vp_settings.set_voice_driver_profile_in_map(pmap, drv, voice=v, rate=r, pitch=p, volume=vol, lang=lang)
                    expected[(lang, drv)] = {"voice": v, "rate": r, "pitch": p, "volume": vol}
            vp_settings.save_voice_driver_profiles(pmap)
            vp_settings.reset_fallback()
            reloaded = vp_settings.get_voice_driver_profiles()
            for (lang, drv), exp in expected.items():
                got = vp_settings.get_voice_driver_profile(drv, lang=lang, profiles=reloaded)
                assert got == exp, f"压测不匹配 ({lang}:{drv}): expected={exp}, got={got}"
    finally:
        vp_settings.set_voice_profiles_file_for_test(None)
        shutil.rmtree(prof_tmp, ignore_errors=True)
    vp_settings.reset_fallback()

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


def check_lx_source_and_player():
    """离线闭环验证 LX Music 自定义源导入/在线更新/沙箱执行与内置伴奏播放器。"""
    import http.server
    import socketserver
    import threading
    import wave

    from sidecar.audio_player import BuiltinAccompanimentPlayer
    from sidecar.lx_source import LxSourceManager, find_node_executable, parse_script_metadata
    from sidecar.lyrics_service import build_lx_music_info, strip_accompaniment_suffix

    assert strip_accompaniment_suffix("稻香 (原版伴奏)") == "稻香"
    assert strip_accompaniment_suffix("后来 (KTV版伴奏)") == "后来"
    plat, info = build_lx_music_info("qqmusic:003aAYrm3GE0Ac", "稻香", "周杰伦", duration=223.0)
    assert plat == "tx" and info["songmid"] == "003aAYrm3GE0Ac" and info["interval"] == "03:43"

    script_template = """/**
 * @name 测试LX音源
 * @description 离线闭环测试自定义源
 * @version {ver}
 * @author TestAuthor
 * @homepage https://example.local/lx
 */
const {{ EVENT_NAMES, request, on, send, utils }} = globalThis.lx;
on(EVENT_NAMES.request, async ({{ source, action, info }}) => {{
  const hash = utils.crypto.md5(info.musicInfo.songmid || 'x');
  const buf = utils.buffer.from(hash, 'utf8');
  const deflated = await utils.zlib.deflate(buf);
  const inflated = await utils.zlib.inflate(deflated);
  if (utils.buffer.bufToString(inflated, 'utf8') !== hash) throw new Error('zlib mismatch');
  return await new Promise((resolve, reject) => {{
    request('{base_url}/api?action=' + action + '&id=' + encodeURIComponent(info.musicInfo.songmid) + '&q=' + encodeURIComponent(info.type || ''), {{ method: 'GET' }}, (err, resp) => {{
      if (err) return reject(err);
      if (action === 'musicUrl') return resolve(resp.body.url);
      if (action === 'lyric') return resolve({{ lyric: resp.body.lyric }});
      reject(new Error('unsupported'));
    }});
  }});
}});
send(EVENT_NAMES.inited, {{
  sources: {{
    tx: {{ type: 'music', actions: ['musicUrl', 'lyric'], qualitys: ['128k', '320k'] }},
    wy: {{ type: 'music', actions: ['musicUrl', 'lyric'], qualitys: ['128k', '320k'] }},
  }},
}});
"""
    meta = parse_script_metadata(script_template.format(ver="1.0.0", base_url="http://127.0.0.1"))
    assert meta["name"] == "测试LX音源" and meta["version"] == "1.0.0" and meta["author"] == "TestAuthor"

    tmp = Path(tempfile.mkdtemp(prefix="vp2-lx-test-"))
    server = None
    try:
        # 1. 生成一段 0.3 秒静音 WAV 供本地播放与闭环测试
        wav_path = tmp / "silence.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 4800)

        state = {"ver": "1.0.0"}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_GET(self):
                base = f"http://127.0.0.1:{self.server.server_address[1]}"
                if self.path == "/README.md":
                    md = (
                        "# Mock LX Repo\n"
                        f"```\n{base}/alpha/latest.js\n```\n"
                        f"```\n{base}/broken/latest.js\n```\n"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/markdown; charset=utf-8")
                    self.send_header("Content-Length", str(len(md)))
                    self.end_headers()
                    self.wfile.write(md)
                elif self.path.startswith("/source.js") or self.path.startswith("/alpha/latest.js"):
                    body = script_template.format(ver=state["ver"], base_url=base).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/broken/latest.js"):
                    body = b"/** @name BrokenSrc @version 0.1 */\nthrow new Error('broken');\n"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/javascript; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/api"):
                    payload = json.dumps({
                        "url": f"{base}/audio.wav",
                        "lyric": "[00:01.00]测试歌词第一句\n[00:04.00]测试歌词第二句\n",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path.startswith("/audio.wav"):
                    raw = wav_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                else:
                    self.send_response(404)
                    self.end_headers()

        server = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base_url = f"http://127.0.0.1:{port}"

        if find_node_executable():
            mgr = LxSourceManager(tmp / "lx_store")
            # 1) 本地 .js 文件导入
            local_js = tmp / "local_src.js"
            local_js.write_text(script_template.format(ver="1.0.0", base_url=base_url), encoding="utf-8")
            rec = mgr.import_file(str(local_js))
            assert rec["init_ok"] is True, f"本地导入校验失败：{rec}"
            assert "tx" in rec["sources"] and "wy" in rec["sources"]

            # 2) 解析音频链接与歌词
            url_res = mgr.resolve_music_url("qqmusic", {"songmid": "003aAYrm3GE0Ac", "name": "稻香", "singer": "周杰伦"})
            assert url_res["ok"] and url_res["url"] == f"{base_url}/audio.wav", f"musicUrl 失败：{url_res}"
            lrc_res = mgr.resolve_lyric("qqmusic", {"songmid": "003aAYrm3GE0Ac", "name": "稻香", "singer": "周杰伦"})
            assert lrc_res["ok"] and "测试歌词第一句" in lrc_res["lyric"], f"lyric 失败：{lrc_res}"

            # 3) 在线 URL 导入与在线更新（版本 1.0.0 -> 1.1.0）
            rec_url = mgr.import_url(f"{base_url}/source.js")
            assert rec_url["init_ok"] and rec_url["version"] == "1.0.0"
            assert "QQ 音乐(tx)" in rec_url["platforms_summary"] and "320k MP3" in rec_url["formats_summary"]
            state["ver"] = "1.1.0"
            updated = mgr.update_source(rec_url["id"])
            assert updated["init_ok"] and updated["version"] == "1.1.0" and updated["changed"] is True

            # 4) 仓库追踪同步（自动发现可用源、过滤失效源、获取可复用在线地址、自动发现更新）
            repo_mgr = LxSourceManager(tmp / "lx_repo_store")
            state["ver"] = "2.0.0"
            sync1 = repo_mgr.sync_repo(base_url)
            assert sync1["ok"] and sync1["discovered"] == 2 and sync1["working"] == 1 and sync1["failed"] == 1 and sync1["added"] == 1, f"仓库首次同步失败：{sync1}"
            ok_entries = [s for s in sync1["sources"] if s.get("init_ok")]
            assert len(ok_entries) == 1 and ok_entries[0]["update_url"] == f"{base_url}/alpha/latest.js"
            assert "QQ 音乐(tx)" in ok_entries[0]["platforms_summary"] and "128k MP3" in ok_entries[0]["formats_summary"]
            # 模拟仓库内音源升级到 2.1.0，验证自动发现更新
            state["ver"] = "2.1.0"
            sync2 = repo_mgr.sync_repo(base_url)
            assert sync2["ok"] and sync2["updated"] == 1 and sync2["working"] == 1, f"仓库增量更新失败：{sync2}"
            upd_all = repo_mgr.update_all()
            assert upd_all["ok"] and upd_all["total"] >= 1

        # 4) 内置伴奏播放器离线闭环测试
        events = []
        player = BuiltinAccompanimentPlayer(on_state=lambda e: events.append(e), cache_dir=tmp / "acc_cache")
        try:
            player.play_file(str(wav_path), title="测试静音伴奏")
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and not any(e.get("status") in {"playing", "ended", "error"} for e in events):
                time.sleep(0.05)
            assert any(e.get("status") in {"playing", "ended"} for e in events), f"内置伴奏播放器未能播放：{events}"
            player.stop()
        finally:
            player.close()
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        shutil.rmtree(tmp, ignore_errors=True)


def check_speech_arbiter_and_subcue():
    """验证语音优先级仲裁（高优提词抢占、低优让路、看门狗防卡死）与长句分拍拆分。"""
    from voicePrompter.core.scheduler import LookaheadScheduler, split_long_lyric_cue
    from voicePrompter.core.speech_arbiter import (
        PRIORITY_COMMAND_ACK,
        PRIORITY_LYRIC_CUE,
        PRIORITY_STALL_REMIND,
        PRIORITY_STATUS,
        SpeechArbiter,
        SpeechTask,
    )

    arb = SpeechArbiter()
    t_status = SpeechTask(1, PRIORITY_STATUS, "正在加载", "zh", "status", 10.0, est_duration=1.5)
    run, pre = arb.submit(t_status, 10.0)
    assert run == t_status and not pre

    # 最高优歌词到来 -> 立即抢占状态提示
    t_cue = SpeechTask(2, PRIORITY_LYRIC_CUE, "沿途幸有你制造", "zh", "prompt", 10.2, est_duration=1.2)
    run, pre = arb.submit(t_cue, 10.2)
    assert run == t_cue and pre is True

    # 低优状态在歌词播报期间到来 -> 自动让路丢弃，绝不打断歌词
    t_status2 = SpeechTask(3, PRIORITY_STATUS, "伴奏已同步", "zh", "status", 10.5, est_duration=1.0)
    run, pre = arb.submit(t_status2, 10.5)
    assert run is None and not pre and arb.active == t_cue

    # 中优指令确认在歌词播报期间到来 -> 不打断歌词，排队等歌词念完立刻补播
    t_cmd = SpeechTask(4, PRIORITY_COMMAND_ACK, "已强制设为粤语", "yue", "command", 10.6, est_duration=1.0, max_wait_seconds=2.5)
    run, pre = arb.submit(t_cmd, 10.6)
    assert run is None and not pre and arb.active == t_cue

    promoted = arb.on_finished(2, 11.4)
    assert promoted == t_cmd and arb.last_prompt_finished_at == 11.4

    # 高优阈值重读到来 -> 立刻抢占中优指令反馈，且看门狗超时自动解锁
    t_rem = SpeechTask(5, PRIORITY_STALL_REMIND, "谁又不需要呵护", "zh", "remind", 11.5, est_duration=1.2)
    run, pre = arb.submit(t_rem, 11.5)
    assert run == t_rem and pre is True
    timed_out, nxt = arb.poll_watchdog(15.0)
    assert timed_out is True and nxt is None and not arb.is_busy and arb.last_prompt_finished_at == 15.0

    # 长句分拍拆分验证
    sp = split_long_lyric_cue("沿途幸有你制造憧憬中所有梦想", 6.68)
    assert sp is not None and sp[0] == "沿途幸有你制造" and sp[1] == "憧憬中所有梦想" and 2.0 <= sp[2] <= 4.2
    sp_space = split_long_lyric_cue("天青色等烟雨 而我在等你", 4.4)
    assert sp_space is not None and sp_space[0] == "天青色等烟雨" and sp_space[1] == "而我在等你"
    assert split_long_lyric_cue("谁又不需要呵护", 4.1) is None

    # LookaheadScheduler 在长句时先报前半段，中段再报后半段
    lrc = "[00:10.00]沿途幸有你制造憧憬中所有梦想\n[00:16.68]仍然值得辛苦但若是离开你\n"
    doc = TimedDocument(lrc, mode="singing_accompaniment")
    sched = LookaheadScheduler()
    sched.sync_media_timeline(8.9, True, now=100.0)
    a1 = sched.poll(doc, 100.0, voice_id="NewAISound:xiaoyan", rate=73, margin_seconds=0.2, min_lookahead=0.8, max_lookahead=2.0)
    p1 = [a for a in a1 if a.kind == "prompt"]
    assert len(p1) == 1 and p1[0].text == "沿途幸有你制造", f"应先报前半段：{p1}"
    a2 = sched.poll(doc, 102.9, voice_id="NewAISound:xiaoyan", rate=73, margin_seconds=0.2, min_lookahead=0.8, max_lookahead=2.0)
    p2 = [a for a in a2 if a.kind == "prompt"]
    assert len(p2) == 1 and p2[0].text == "憧憬中所有梦想" and p2[0].reason == "sub_cue", f"应在句中报后半段：{p2}"

    # 单一提前余量算法边界单调性校验（消除 min > max 配置冲突）
    from voicePrompter.core.scheduler import compute_lookahead_bounds
    lo0, hi0 = compute_lookahead_bounds(0.0)
    lo2, hi2 = compute_lookahead_bounds(0.2)
    lo15, hi15 = compute_lookahead_bounds(1.5)
    assert 0.5 <= lo0 < hi0 and lo0 < lo2 < lo15 and hi0 < hi2 < hi15 <= 3.2

    # 语音命令逐项勾选禁用：禁用后不触发，但保留关键字供重新勾选恢复
    vp_settings.reset_fallback()
    vp_settings.save_voice_commands_overrides({"next_sentence": ["下一句", "切一句"]}, disabled={"next_sentence"})
    eff_run = vp_settings.get_effective_voice_commands(include_disabled=False)
    eff_ui = vp_settings.get_effective_voice_commands(include_disabled=True)
    assert eff_run["next_sentence"] == []
    assert eff_ui["next_sentence"] == ["下一句", "切一句"]
    assert parse_voice_command("下一句", commands=eff_run) is None
    assert parse_voice_command("切一句", commands=eff_ui) == ("control", "next_sentence")
    vp_settings.reset_fallback()


def main() -> int:
    check_phonetics()
    check_lrc_and_document()
    check_hybrid_matcher()
    check_lookahead_scheduler()
    check_speech_arbiter_and_subcue()
    check_state_and_menu_sync()
    check_local_lyrics_cache()
    check_voice_commands_and_rate()
    check_vad_and_sidecar_protocol()
    check_phase1_asr_enhancements()
    check_phase2_language_packs_and_mixed_en()
    check_phase4_forced_aligner()
    check_voice_host_ear_routing()
    check_exit_safety_guards()
    check_lx_source_and_player()
    from tests.test_zero_to_deployed import run_all as run_zero_to_deployed
    run_zero_to_deployed()
    print("Voice Prompter 2.0 自动化自检：全部通过！")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
