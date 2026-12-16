"""Phase 9 — Automatic old-file cleanup service."""

from __future__ import annotations

import os
import time
from typing import Any, Iterable


def safe_remove_file(*paths: str | os.PathLike | None) -> int:
    """Safely remove one or more local files if present. Never raises on OS errors."""
    removed = 0
    seen: set[str] = set()
    for raw in paths:
        if not raw:
            continue
        p = str(raw)
        if p in seen:
            continue
        seen.add(p)
        try:
            if os.path.isfile(p):
                os.remove(p)
                removed += 1
        except OSError:  # noqa: BLE001 - best-effort cleanup
            pass
    return removed


def extract_telegram_file_id(sent_msg: Any) -> str | None:
    """Extract Telegram cloud ``file_id`` from a sent ``Message`` (document or photo)."""
    if sent_msg is None:
        return None
    doc = getattr(sent_msg, "document", None)
    if doc is not None and getattr(doc, "file_id", None):
        return str(doc.file_id)
    photos = getattr(sent_msg, "photo", None)
    if isinstance(photos, (list, tuple)) and photos:
        last = photos[-1]
        if getattr(last, "file_id", None):
            return str(last.file_id)
    return None


def cleanup_old_files(
    directories: Iterable[str] = ("uploads", "exports"),
    max_age_days: int = 1,
) -> int:
    """Delete files older than ``max_age_days`` inside ``directories``.

    Safe when directories do not exist and ignores per-file OS errors.
    Returns the number of removed files.
    """
    cutoff = time.time() - (max_age_days * 86400)
    removed = 0

    for root_dir in directories:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir):
            for fname in filenames:
                fpath = os.path.join(dirpath, fname)
                try:
                    if os.path.getmtime(fpath) < cutoff:
                        os.remove(fpath)
                        removed += 1
                except OSError:  # noqa: BLE001 - best-effort cleanup
                    pass

    return removed


def get_storage_usage(
    directories: Iterable[str] = ("uploads", "exports"),
) -> dict[str, object]:
    """Compute file count and disk usage (bytes + MB) across ``directories``."""
    total_files = 0
    total_bytes = 0
    per_dir: dict[str, dict[str, int]] = {}

    for root_dir in directories:
        d_files = 0
        d_bytes = 0
        if root_dir and os.path.isdir(root_dir):
            for dirpath, _, filenames in os.walk(root_dir):
                for fname in filenames:
                    fpath = os.path.join(dirpath, fname)
                    try:
                        size = os.path.getsize(fpath)
                        d_files += 1
                        d_bytes += size
                    except OSError:
                        pass
        per_dir[root_dir] = {"files": d_files, "bytes": d_bytes}
        total_files += d_files
        total_bytes += d_bytes

    return {
        "files": total_files,
        "bytes": total_bytes,
        "mb": round(total_bytes / (1024.0 * 1024.0), 2),
        "per_dir": per_dir,
    }
