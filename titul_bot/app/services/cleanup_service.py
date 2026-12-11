"""Phase 9 — Automatic old-file cleanup service."""

from __future__ import annotations

import os
import time
from typing import Iterable


def cleanup_old_files(
    directories: Iterable[str] = ("uploads", "exports"),
    max_age_days: int = 30,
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
