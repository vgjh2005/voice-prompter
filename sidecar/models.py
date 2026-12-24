"""本地模型清单校验、硬件档位资格判定与自动档位选择。"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from .config import TIER_VRAM_GIB

MANIFEST_PATH = Path(__file__).resolve().parent / "models.json"


def load_manifest() -> dict:
    data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    return data["models"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_gpu() -> dict:
    try:
        try:
            import numpy  # noqa: F401  # 防止 Windows 上 torch._C 嵌套导入 numpy._core._multiarray_umath 死锁
        except ImportError:
            pass
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return {
                "cudaAvailable": True,
                "name": str(props.name),
                "vramGiB": round(props.total_memory / (1024 ** 3), 2),
            }
    except Exception:
        pass
    return {"cudaAvailable": False, "name": "", "vramGiB": 0.0}


def runtime_available(runtime: str, model_dir: str | Path | None = None) -> bool:
    """使用 importlib.util.find_spec 毫秒级独立校验每组模型的全部必需依赖（含公共音频基础层）。"""
    import importlib.util

    def has_all(*mods: str) -> bool:
        return all(importlib.util.find_spec(m) is not None for m in mods)

    if not has_all("numpy", "sounddevice", "soxr"):
        return False
    if runtime in {"sensevoice", "firered", "sherpa"}:
        return has_all("sherpa_onnx")
    if runtime == "llama":
        from .runtime_manager import find_llama_server
        return find_llama_server(model_dir) is not None
    if runtime == "qwen":
        return has_all("torch", "qwen_asr", "transformers", "accelerate", "librosa", "soundfile", "nagisa")
    return False


class ModelStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def tier_dir(self, tier: str) -> Path:
        return self.root / tier

    def inspect(self, tier: str, verify_hash: bool = False) -> dict:
        manifest = load_manifest()
        if tier not in manifest:
            return {"tier": tier, "valid": False, "reason": "未知档位"}
        info = manifest[tier]
        folder = self.tier_dir(tier)
        files_spec = info["files"]
        total_size = sum(int(meta["size"]) for meta in files_spec.values())
        missing = []
        corrupted = []
        present_bytes = 0
        for rel, meta in files_spec.items():
            target = folder / rel
            if not target.is_file():
                missing.append(rel)
                continue
            size = target.stat().st_size
            present_bytes += size
            if size != int(meta["size"]):
                corrupted.append(rel)
            elif verify_hash and sha256_file(target).lower() != str(meta["sha256"]).lower():
                corrupted.append(rel)
        valid = not missing and not corrupted
        reason = ""
        if missing:
            reason = f"缺少 {len(missing)} 个文件"
        elif corrupted:
            reason = f"{len(corrupted)} 个文件校验失败"
        return {
            "tier": tier,
            "displayName": info["displayName"],
            "version": info["version"],
            "runtime": info["runtime"],
            "kind": info.get("kind", "asr"),
            "runtimeReady": runtime_available(info["runtime"], model_dir=self.root),
            "valid": valid,
            "path": str(folder),
            "totalBytes": total_size,
            "presentBytes": present_bytes,
            "missing": missing,
            "corrupted": corrupted,
            "reason": reason,
        }

    def inspect_all(self, verify_hash: bool = False) -> dict[str, dict]:
        return {tier: self.inspect(tier, verify_hash=verify_hash) for tier in load_manifest()}

    def delete_tier(self, tier: str) -> dict:
        """删除指定档位的已下载模型及暂存分片，返回释放字节数。"""
        freed = 0
        existed = False
        for folder in (self.tier_dir(tier), self.root / ".staging" / tier, self.root / ".staging" / f"{tier}-import"):
            if folder.exists():
                existed = True
                for item in folder.rglob("*"):
                    if item.is_file():
                        try:
                            freed += item.stat().st_size
                        except OSError:
                            pass
                shutil.rmtree(folder, ignore_errors=True)
        return {"tier": tier, "existed": existed, "freedBytes": freed}

    def clear_staging(self) -> dict:
        """清理模型暂存下载分片目录（.staging），释放中断下载占用的临时空间。"""
        staging = self.root / ".staging"
        freed = 0
        removed = 0
        if staging.exists():
            for item in staging.rglob("*"):
                if item.is_file():
                    try:
                        freed += item.stat().st_size
                        removed += 1
                    except OSError:
                        pass
            shutil.rmtree(staging, ignore_errors=True)
        return {"freedBytes": freed, "removedFiles": removed}

    def choose_tier(self, requested: str = "auto") -> tuple[str, Path]:
        statuses = self.inspect_all(verify_hash=False)
        req = (requested or "auto").strip().lower()
        if req != "auto":
            st = statuses.get(req)
            if not st or st.get("kind", "asr") != "asr":
                raise RuntimeError(f"档位 {req} 不是语音识别模型，无法作为主识别引擎加载")
            if not st["valid"]:
                raise RuntimeError(f"所选档位 {req} 的模型尚未就绪（{(st or {}).get('reason', '未下载')}）")
            if not st["runtimeReady"]:
                raise RuntimeError(f"所选档位 {req} 的运行库（{st['runtime']}）未安装")
            return req, Path(st["path"])

        gpu = probe_gpu()
        # 自动选择：优先已就绪的高性价比 GGUF 档位，再回退到原精度 PyTorch 档位、轻量档与 FireRedASR。
        order = ["low", "firered"]
        if gpu["cudaAvailable"] and gpu["vramGiB"] >= TIER_VRAM_GIB["medium"]:
            order.insert(0, "medium")
        if gpu["cudaAvailable"] and gpu["vramGiB"] >= TIER_VRAM_GIB["high"]:
            order.insert(0, "high")
        order = ["high_gguf", "medium_gguf", *order]
        for candidate in order:
            st = statuses.get(candidate)
            if st and st["valid"] and st["runtimeReady"]:
                return candidate, Path(st["path"])
        raise RuntimeError("未找到可用的本地识别模型，请在“语音识别与模型智能部署”中下载或导入模型")
