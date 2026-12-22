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
                pct = int(round((completed_before / max(1, total_all)) * 100))
                self._writer.send(
                    "downloadProgress", request_id=request_id,
                    tier=tier, file=rel, stage="cached", percent=pct,
                    downloadedBytes=completed_before, totalBytes=total_all,
                    message=f"正在复用已校验文件 {rel}（{pct}%）",
                )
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
                            tier=tier, file=name, stage="downloading", percent=pct,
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

        self._commit(store, tier, staging, request_id=request_id)
        return store.inspect(tier, verify_hash=True)

    def _commit(self, store: ModelStore, tier: str, staging: Path, request_id: int = 0) -> None:
        self._check_cancel()
        final_dir = store.tier_dir(tier)
        final_dir.mkdir(parents=True, exist_ok=True)
        manifest = load_manifest()[tier]["files"]
        total_files = max(1, len(manifest))
        moved: list[tuple[Path, Path]] = []
        try:
            for idx, rel in enumerate(manifest, 1):
                self._check_cancel()
                pct = int(round((idx / total_files) * 100))
                self._writer.send(
                    "downloadProgress", request_id=request_id,
                    tier=tier, file=rel, stage="committing", percent=pct,
                    message=f"正在部署并移动模型文件（{idx}/{total_files}，{pct}%）：{rel}",
                )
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

    def import_offline(self, tier: str, source_path: str, model_root: str, request_id: int = 0) -> dict:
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
                        members = zf.infolist()
                        total_m = max(1, len(members))
                        for idx, info in enumerate(members, 1):
                            self._check_cancel()
                            pct = int(round((idx / total_m) * 45))
                            self._writer.send(
                                "importProgress", request_id=request_id,
                                tier=tier, stage="extracting", file=info.filename, percent=pct,
                                message=f"正在解压离线包（{idx}/{total_m}，{pct}%）：{info.filename}",
                            )
                            zf.extract(info, tmp_extract)
                elif lower.endswith((".tar.gz", ".tgz", ".tar")):
                    with tarfile.open(src, "r:*") as tf:
                        members = tf.getmembers()
                        total_m = max(1, len(members))
                        for idx, member in enumerate(members, 1):
                            self._check_cancel()
                            pct = int(round((idx / total_m) * 45))
                            self._writer.send(
                                "importProgress", request_id=request_id,
                                tier=tier, stage="extracting", file=member.name, percent=pct,
                                message=f"正在解压离线包（{idx}/{total_m}，{pct}%）：{member.name}",
                            )
                            tf.extract(member, tmp_extract)
                else:
                    raise ValueError("仅支持文件夹、.zip 或 .tar.gz 离线模型包")
                search_dir = tmp_extract
            index_by_name = {p.name: p for p in search_dir.rglob("*") if p.is_file()}
            base_pct = 45 if src.is_file() else 0
            span_pct = 100 - base_pct
            total_files = max(1, len(files_spec))
            for idx, (rel, meta) in enumerate(files_spec.items(), 1):
                self._check_cancel()
                cand = search_dir / rel
                if not cand.is_file():
                    cand = index_by_name.get(Path(rel).name)
                if cand is None or not cand.is_file():
                    raise FileNotFoundError(f"离线包缺少必需文件：{rel}")
                verify_pct = base_pct + int(round(((idx - 0.5) / total_files) * span_pct))
                self._writer.send(
                    "importProgress", request_id=request_id,
                    tier=tier, stage="verifying", file=rel, percent=verify_pct,
                    message=f"正在校验 SHA-256（{idx}/{total_files}，{verify_pct}%）：{rel}",
                )
                actual_sha = sha256_file(cand)
                if actual_sha.lower() != str(meta["sha256"]).lower():
                    raise ValueError(f"离线文件 SHA-256 校验失败：{rel}")
                copy_pct = base_pct + int(round((idx / total_files) * span_pct))
                self._writer.send(
                    "importProgress", request_id=request_id,
                    tier=tier, stage="copying", file=rel, percent=min(99, copy_pct),
                    message=f"正在复制离线模型文件（{idx}/{total_files}，{min(99, copy_pct)}%）：{rel}",
                )
                dst = staging / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, dst)
            self._commit(store, tier, staging, request_id=request_id)
            return store.inspect(tier, verify_hash=True)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
            if tmp_extract is not None:
                shutil.rmtree(tmp_extract, ignore_errors=True)
