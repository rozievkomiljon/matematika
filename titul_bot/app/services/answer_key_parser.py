"""Bracket-aware answer-key text parser for closed (MCQ) and open math answers.

Preserves semicolons, commas, and spaces inside mathematical brackets such as
``[1; 3)``, ``(0; 5]``, ``[-1; 4)``, ``(-oo; 2]``, ``{2; -3}``, as well as
Uzbek decimal commas (``0,5``), while cleanly splitting newline-, comma-,
semicolon-, and space-separated question/answer pairs.
"""

from __future__ import annotations

import re
from typing import Any

_OPEN_BRACKETS = "([{"
_CLOSE_BRACKETS = ")]}"

_Q_COLON_TOKEN_RE = re.compile(r"^(\d+[ab]?)\s*:(.*)$", re.IGNORECASE)
_Q_CLOSED_COMPACT_RE = re.compile(r"^(\d+)([A-Fa-f])$")
_Q_NUM_ONLY_RE = re.compile(r"^(\d+)$")
_LETTER_ONLY_RE = re.compile(r"^([A-Fa-f])$")

_VARIANT_HEADER_RE = re.compile(
    r"(?im)(?:^|\n)\s*(?:variant|v)\s*[-:#]?\s*([1-4])\s*[:\-]?\s*"
)


def _split_top_level_segments(text: str) -> list[str]:
    """Split ``text`` on newlines, ``;``, and non-decimal ``,`` ONLY at bracket depth 0."""
    segments: list[str] = []
    buf: list[str] = []
    depth = 0
    n = len(text)

    for i, ch in enumerate(text):
        if ch in _OPEN_BRACKETS:
            depth += 1
            buf.append(ch)
            continue
        if ch in _CLOSE_BRACKETS:
            depth = max(0, depth - 1)
            buf.append(ch)
            continue

        if depth == 0:
            if ch in "\r\n;":
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                continue
            if ch == ",":
                prev_ch = text[i - 1] if i > 0 else ""
                next_ch = text[i + 1] if i + 1 < n else ""
                # Preserve Uzbek/Russian decimal commas like 0,5 or 1,25
                if prev_ch.isdigit() and next_ch.isdigit():
                    buf.append(ch)
                    continue
                seg = "".join(buf).strip()
                if seg:
                    segments.append(seg)
                buf = []
                continue

        buf.append(ch)

    tail = "".join(buf).strip()
    if tail:
        segments.append(tail)
    return segments


def _tokenize_outside_brackets(segment: str) -> list[str]:
    """Split a segment on whitespace ONLY outside brackets so ``[1; 3)`` stays intact."""
    tokens: list[str] = []
    buf: list[str] = []
    depth = 0

    for ch in segment:
        if ch in _OPEN_BRACKETS:
            depth += 1
            buf.append(ch)
            continue
        if ch in _CLOSE_BRACKETS:
            depth = max(0, depth - 1)
            buf.append(ch)
            continue
        if depth == 0 and ch.isspace():
            tok = "".join(buf).strip()
            if tok:
                tokens.append(tok)
            buf = []
            continue
        buf.append(ch)

    tail = "".join(buf).strip()
    if tail:
        tokens.append(tail)
    return tokens


def _is_question_start(tokens: list[str], idx: int) -> bool:
    """True when ``tokens[idx]`` starts a new question entry."""
    tok = tokens[idx]
    if _Q_COLON_TOKEN_RE.match(tok):
        return True
    if _Q_CLOSED_COMPACT_RE.match(tok):
        return True
    if _Q_NUM_ONLY_RE.match(tok) and idx + 1 < len(tokens):
        nxt = tokens[idx + 1]
        if _LETTER_ONLY_RE.match(nxt) or nxt.startswith(":"):
            return True
    return False


def _store(
    q: str,
    val: str,
    closed: dict[str, str],
    open_: dict[str, str],
) -> None:
    """Store a parsed answer into ``closed`` or ``open`` based on label & value."""
    q_clean = q.strip()
    val_clean = val.strip()
    if not q_clean or not val_clean:
        return
    m = re.match(r"^(\d+)([ab])$", q_clean, re.IGNORECASE)
    if m:
        open_[f"{m.group(1)}{m.group(2).lower()}"] = val_clean
    elif re.match(r"^\d+$", q_clean) and not re.match(r"^[A-Fa-f]$", val_clean):
        open_[q_clean] = val_clean
    else:
        closed[q_clean] = val_clean.upper()


def parse_answer_key_text(text: str) -> dict[str, dict[str, str]]:
    """Parse teacher answer-key text into ``{"closed": {...}, "open": {...}}``.

    Supports:
      * Closed compact & spaced: ``1A 2B 3C``, ``1 A 2 B``, ``1:A 2:B``
      * Open math expressions & intervals: ``36a: 1/2``, ``38b: [1; 3)``,
        ``41b: (0; 5]``, ``41b: [-1; 4)``, ``42a: (-oo; 1) U [3; +oo)``,
        ``43a: {2; -3}``, ``36b: 0,5``
      * Newline-, comma-, semicolon-, or space-separated entries (semicolons
        and spaces inside brackets are NEVER treated as entry separators).
    """
    closed: dict[str, str] = {}
    open_: dict[str, str] = {}
    if not text or not text.strip():
        return {"closed": closed, "open": open_}

    for segment in _split_top_level_segments(text):
        tokens = _tokenize_outside_brackets(segment)
        i = 0
        while i < len(tokens):
            tok = tokens[i]

            # Case 1: "38b: [1; 3)", "38b:[1; 3)", "1:A", "36a: 1/2"
            m_col = _Q_COLON_TOKEN_RE.match(tok)
            if m_col:
                q_part = m_col.group(1).strip()
                first_val = m_col.group(2).strip()
                val_parts: list[str] = [first_val] if first_val else []
                i += 1
                while i < len(tokens) and not _is_question_start(tokens, i):
                    val_parts.append(tokens[i])
                    i += 1
                if val_parts:
                    _store(q_part, " ".join(val_parts), closed, open_)
                continue

            # Case 2: "38b" followed by ":" or ":[1; 3)"
            if (
                re.match(r"^\d+[ab]?$", tok, re.IGNORECASE)
                and i + 1 < len(tokens)
                and tokens[i + 1].startswith(":")
            ):
                q_part = tok
                rest = tokens[i + 1][1:].strip()
                val_parts = [rest] if rest else []
                i += 2
                while i < len(tokens) and not _is_question_start(tokens, i):
                    val_parts.append(tokens[i])
                    i += 1
                if val_parts:
                    _store(q_part, " ".join(val_parts), closed, open_)
                continue

            # Case 3: "1A" -> closed question 1, answer A
            m_compact = _Q_CLOSED_COMPACT_RE.match(tok)
            if m_compact:
                closed[m_compact.group(1)] = m_compact.group(2).upper()
                i += 1
                continue

            # Case 4: "1" followed by "A"
            m_num = _Q_NUM_ONLY_RE.match(tok)
            if m_num and i + 1 < len(tokens):
                m_let = _LETTER_ONLY_RE.match(tokens[i + 1])
                if m_let:
                    closed[m_num.group(1)] = m_let.group(1).upper()
                    i += 2
                    continue

            i += 1

    return {"closed": closed, "open": open_}


def parse_multi_variant_key_text(text: str) -> dict[str, dict[str, Any]] | None:
    """Parse optional multi-variant pasted text like ``V1: ...\\nV2: ...``."""
    matches = list(_VARIANT_HEADER_RE.finditer(text or ""))
    if not matches:
        return None
    variants: dict[str, dict[str, Any]] = {}
    for idx, m in enumerate(matches):
        v = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        chunk = text[start:end].strip()
        parsed = parse_answer_key_text(chunk)
        if parsed.get("closed") or parsed.get("open"):
            variants[v] = parsed
    return variants or None
