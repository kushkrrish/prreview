"""Code-anchored fingerprinting for PR review findings.

Generates stable SHA-256 identifiers based on code location and content
(file_path, enclosing_symbol, anchor_hash, category) rather than LLM prose,
so rephrased comments and line-number shifts across commits stay aligned.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Mapping, Sequence


_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class AnchorInfo:
    """Line-level code metadata extracted from a FileDiff hunk."""
    code_line: str
    context_before: str = ""
    context_after: str = ""


def normalize_code(text: str) -> str:
    """Collapse whitespace so minor formatting changes don't break anchors."""
    return _WHITESPACE_RE.sub(" ", text.strip())


def compute_anchor_hash(
    code_line: str,
    context_before: str = "",
    context_after: str = "",
) -> str:
    """SHA-256 hex digest of the whitespace-normalized line + optional context."""
    parts = [
        normalize_code(context_before),
        normalize_code(code_line),
        normalize_code(context_after),
    ]
    payload = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_fingerprint(
    *,
    file_path: str,
    enclosing_symbol: str | None,
    anchor_hash: str,
    category: str,
) -> str:
    """Stable finding fingerprint (64-char hex SHA-256).

    Intentionally excludes raw LLM comment wording and raw line_number so
    minor rephrasing or line shifts across commits keep the same ticket ID.
    """
    symbol = (enclosing_symbol or "").strip()
    cat = (category or "").strip().lower()
    raw = f"{file_path}\n{symbol}\n{anchor_hash}\n{cat}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def find_enclosing_symbol(
    line_number: int | None,
    symbol_spans: Sequence[tuple[int, int, str]],
) -> str | None:
    """Return the tightest enclosing AST symbol covering ``line_number``.

    ``symbol_spans`` holds ``(start_line, end_line, symbol_name)`` tuples.
    """
    if line_number is None or not symbol_spans:
        return None
    matches = [
        (end - start, name)
        for start, end, name in symbol_spans
        if start <= line_number <= end and name
    ]
    if not matches:
        return None
    # Pick the narrowest span (e.g., method over class)
    matches.sort(key=lambda item: item[0])
    return matches[0][1]


def build_finding_identity(
    *,
    file_path: str,
    line_number: int | None,
    category: str,
    line_index: Mapping[str, Mapping[int, AnchorInfo]] | None = None,
    symbol_spans_by_file: Mapping[str, Sequence[tuple[int, int, str]]] | None = None,
    fallback_code_line: str = "",
) -> tuple[str, str, str | None]:
    """Return ``(fingerprint, anchor_hash, enclosing_symbol)`` for a finding."""
    anchor_info = None
    if line_index and line_number is not None:
        anchor_info = line_index.get(file_path, {}).get(line_number)

    if anchor_info is not None:
        anchor_hash = compute_anchor_hash(
            anchor_info.code_line,
            anchor_info.context_before,
            anchor_info.context_after,
        )
    else:
        anchor_hash = compute_anchor_hash(fallback_code_line)

    enclosing_symbol = find_enclosing_symbol(
        line_number,
        symbol_spans_by_file.get(file_path, ()) if symbol_spans_by_file else (),
    )
    fingerprint = compute_fingerprint(
        file_path=file_path,
        enclosing_symbol=enclosing_symbol,
        anchor_hash=anchor_hash,
        category=category,
    )
    return fingerprint, anchor_hash, enclosing_symbol