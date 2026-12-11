"""Phase 6 — Fuzzy student roster matcher for OCR'd Uzbek names."""

from __future__ import annotations

import re
from difflib import SequenceMatcher

_APOSTROPHES = re.compile(r"['’‘ʻʼ`´ˈ]")
_WHITESPACE = re.compile(r"\s+")


def _normalize_name(name: str) -> str:
    """Normalize an Uzbek Latin name for comparison.

    Lowercases, collapses whitespace, and strips apostrophe variants
    (``o'``, ``oʻ``, ``o’``, ``g'``, ``gʻ``, etc.) so minor OCR apostrophe
    differences do not penalize similarity.
    """
    cleaned = _APOSTROPHES.sub("", name.strip().lower())
    return _WHITESPACE.sub(" ", cleaned)


def _score_candidate(ocr_name: str, candidate: str) -> float:
    norm_ocr = _normalize_name(ocr_name)
    norm_cand = _normalize_name(candidate)
    if not norm_ocr or not norm_cand:
        return 0.0
    ratio = SequenceMatcher(None, norm_ocr, norm_cand).ratio()
    ocr_tokens = sorted(norm_ocr.split())
    cand_tokens = sorted(norm_cand.split())
    if len(ocr_tokens) >= 2 and len(cand_tokens) >= 2:
        sorted_ratio = SequenceMatcher(
            None, " ".join(ocr_tokens), " ".join(cand_tokens)
        ).ratio()
        ratio = max(ratio, sorted_ratio)
    return ratio


def top_roster_matches(
    ocr_name: str,
    roster: list[str] | None,
    limit: int = 4,
) -> list[str]:
    """Return up to ``limit`` closest canonical names from ``roster`` sorted by similarity."""
    if not roster or limit <= 0:
        return []

    unique_candidates: list[str] = []
    seen: set[str] = set()
    for candidate in roster:
        c = (candidate or "").strip()
        if c and c not in seen:
            seen.add(c)
            unique_candidates.append(c)

    if not ocr_name or not ocr_name.strip():
        return unique_candidates[:limit]

    scored = [
        (_score_candidate(ocr_name, cand), -idx, cand)
        for idx, cand in enumerate(unique_candidates)
    ]
    scored.sort(reverse=True)
    return [cand for _, _, cand in scored[:limit]]


def match_student_name(
    ocr_name: str,
    roster: list[str] | None,
    threshold: float = 0.72,
) -> str:
    """Match an OCR-extracted name against an optional group roster.

    If ``roster`` is non-empty and the best ``difflib.SequenceMatcher`` match
    achieves at least ``threshold``, returns the exact canonical name from
    ``roster``; otherwise returns ``ocr_name`` unchanged.
    """
    if not ocr_name or not roster:
        return ocr_name

    norm_ocr = _normalize_name(ocr_name)
    if not norm_ocr:
        return ocr_name

    best_name: str | None = None
    best_score = 0.0

    for candidate in roster:
        if not candidate or not candidate.strip():
            continue
        ratio = _score_candidate(ocr_name, candidate)
        if ratio > best_score:
            best_score = ratio
            best_name = candidate

    if best_name is not None and best_score >= threshold:
        return best_name
    return ocr_name
