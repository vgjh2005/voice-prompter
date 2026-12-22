"""部署与下载阶段/25% 节点节流语音提示器（纯标准库，便于独立测试）。"""
from __future__ import annotations

import re

_TORCH_PCT_RE = re.compile(r"8\s*线程下载\s*CUDA\s*PyTorch(?:（[^）]*）)?[：:]\s*(\d+)%")

_TIER_NAMES = {
    "low": "轻量档模型",
    "firered": "FireRedASR 模型",
    "whisper": "Whisper Turbo 模型",
    "medium": "平衡档模型",
    "high": "高精度档模型",
}


class DeployProgressAnnouncer:
    """在阶段切换和 25%/50%/75% 节点各轻报一次，绝不刷屏打断 NVDA。"""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._last_stage_key = ""
        self._milestones: dict[str, int] = {}

    def on_stage(self, stage: str, message: str) -> str | None:
        if stage not in {"runtime", "model"} or not message:
            return None
        key = f"{stage}:{message}"
        if key == self._last_stage_key:
            return None
        self._last_stage_key = key
        return message

    def on_runtime_text(self, text: str) -> str | None:
        m = _TORCH_PCT_RE.search(text or "")
        if not m:
            return None
        return self._check_milestone("cuda_torch", "CUDA PyTorch 下载", int(m.group(1)))

    def on_model_progress(self, tier: str, percent: int) -> str | None:
        return self._check_milestone(f"model:{tier}", f"{_TIER_NAMES.get(tier, tier)}下载", int(percent))

    def _check_milestone(self, key: str, label: str, pct: int) -> str | None:
        last = self._milestones.get(key, 0)
        for mark in (75, 50, 25):
            if pct >= mark > last:
                self._milestones[key] = mark
                return f"{label}已完成 {mark}%"
        return None
