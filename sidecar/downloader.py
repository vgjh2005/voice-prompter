"""模型下载、SHA-256 原子提交与离线导入（支持 .zip / .tar.gz / 文件夹）。"""
from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
import threading
import zipfile
from pathlib import Path

from .models import ModelStore, load_manifest, sha256_file
from .parallel_download import download_parallel


def _repo_file_urls(repositories: dict, filename: str, mirror: str = "cn_direct") -> list[tuple[str, bool]]:
    """根据下载源策略生成 (url, bypass_proxy) 候选列表；cn_direct 优先走国内直连绕过代理省流量。"""
    ms = repositories.get("modelscope", "")
    hf = repositories.get("huggingface", "")
    urls: list[tuple[str, bool]] = []
    if mirror == "cn_direct":
        if ms:
            urls.append((f"https://modelscope.cn/models/{ms}/resolve/master/{filename}", True))
        if hf:
            urls.append((f"https://hf-mirror.com/{hf}/resolve/main/{filename}", True))
            urls.append((f"https://huggingface.co/{hf}/resolve/main/{filename}", False))
    elif mirror == "official":
        if hf:
            urls.append((f"https://huggingface.co/{hf}/resolve/main/{filename}", False))
        if ms:
            urls.append((f"https://modelscope.cn/models/{ms}/resolve/master/{filename}", False))
    else:
        if mirror in {"auto", "modelscope"} and ms:
            urls.append((f"https://modelscope.cn/models/{ms}/resolve/master/{filename}", False))
        if mirror in {"auto", "huggingface"} and hf:
            urls.append((f"https://huggingface.co/{hf}/resolve/main/{filename}", False))
    return urls


class ModelDownloader:
    def __init__(self, writer, cancel_event: threading.Event):
        self._writer = writer
        self._cancel = cancel_event

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise InterruptedError("已取消模型任务")

    def download(self, tier: str, model_root: str, mirror: str = "cn_direct", request_id: int = 0) -> dict:
        manifest = load_manifest()
        if tier not in manifest:
            raise ValueError(f"未知模型档位：{tier}")
        info = manifest[tier]
        store = ModelStore(model_root)
        staging = store.root / ".staging" / tier
        staging.mkdir(parents=True, exist_ok=True)
        files_spec = info["files"]
        total_all = sum(int(meta["size"]) for meta in files_spec.values())
        completed_before = 0

        for rel, meta in files_spec.items():
            self._check_cancel()
            target = staging / rel
            expected_size = int(meta["size"])
            expected_sha = str(meta["sha256"])
            if target.is_file() and target.stat().st_size == expected_size and sha256_file(target).lower() == expected_sha.lower():
                completed_before += expected_size
                continue
            urls = _repo_file_urls(info["repositories"], rel, mirror=mirror)
            if not urls:
                raise RuntimeError(f"没有可用的下载地址：{rel}")
            downloaded_ok = False
            last_err = None
            for entry in urls:
                url, bypass_proxy = entry if isinstance(entry, tuple) else (str(entry), False)
                try:
                    def report(done_bytes: int, _file_total: int, base=completed_before, name=rel):
                        overall = min(total_all, base + done_bytes)
                        pct = int(round((overall / max(1, total_all)) * 100))
                        self._writer.send(
                            "downloadProgress", request_id=request_id,
                            tier=tier, file=name, percent=pct,
                            downloadedBytes=overall, totalBytes=total_all,
                        )

                    download_parallel(
                        url, target,
                        expected_size=expected_size, expected_sha256=expected_sha,
                        workers=8, bypass_proxy=bypass_proxy,
                        cancel_event=self._cancel, on_progress=report,
                    )
                    downloaded_ok = True
                    break
                except InterruptedError:
                    raise
                except Exception as exc:
                    last_err = exc
            if not downloaded_ok:
                raise RuntimeError(f"下载 {rel} 失败：{last_err}")
            completed_before += expected_size

        self._commit(store, tier, staging)
        return store.inspect(tier, verify_hash=True)

    def _commit(self, store: ModelStore, tier: str, staging: Path) -> None:
        self._check_cancel()
        final_dir = store.tier_dir(tier)
        final_dir.mkdir(parents=True, exist_ok=True)
        manifest = load_manifest()[tier]["files"]
        moved: list[tuple[Path, Path]] = []
        try:
            for rel in manifest:
                self._check_cancel()
                src = staging / rel
                dst = final_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                os.replace(src, dst)
                moved.append((src, dst))
        except Exception:
            for src, dst in reversed(moved):
                try:
                    if dst.is_file():
                        os.replace(dst, src)
                except OSError:
                    pass
            raise
        shutil.rmtree(staging, ignore_errors=True)

    def import_offline(self, tier: str, source_path: str, model_root: str) -> dict:
        manifest = load_manifest()
        if tier not in manifest:
            raise ValueError(f"未知模型档位：{tier}")
        files_spec = manifest[tier]["files"]
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"找不到离线模型路径：{source_path}")
        store = ModelStore(model_root)
        staging = store.root / ".staging" / f"{tier}-import"
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True, exist_ok=True)
        tmp_extract = None
        try:
            search_dir = src
            if src.is_file():
                tmp_extract = Path(tempfile.mkdtemp(prefix="vp2-import-"))
                lower = src.name.lower()
                if lower.endswith(".zip"):
                    with zipfile.ZipFile(src, "r") as zf:
                        zf.extractall(tmp_extract)
                elif lower.endswith((".tar.gz", ".tgz", ".tar")):
                    with tarfile.open(src, "r:*") as tf:
                        tf.extractall(tmp_extract)
                else:
                    raise ValueError("仅支持文件夹、.zip 或 .tar.gz 离线模型包")
                search_dir = tmp_extract
            index_by_name = {p.name: p for p in search_dir.rglob("*") if p.is_file()}
            for rel, meta in files_spec.items():
                self._check_cancel()
                cand = search_dir / rel
                if not cand.is_file():
                    cand = index_by_name.get(Path(rel).name)
                if cand is None or not cand.is_file():
                    raise FileNotFoundError(f"离线包缺少必需文件：{rel}")
                actual_sha = sha256_file(cand)
                if actual_sha.lower() != str(meta["sha256"]).lower():
                    raise ValueError(f"离线文件 SHA-256 校验失败：{rel}")
                dst = staging / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, dst)
            self._commit(store, tier, staging)
            return store.inspect(tier, verify_hash=True)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            if tmp_extract is not None:
                shutil.rmtree(tmp_extract, ignore_errors=True)
