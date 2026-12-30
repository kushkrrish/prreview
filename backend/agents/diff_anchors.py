"""Stable, dependency-free helpers for code-anchored fingerprints.

* parse_new_line_map(patch)  -> {new_file_line_number: line_text}  (from the raw unified diff)
* anchor_hash(...)           -> sha256 of the flagged code line, or None (never of empty text)
* python_symbol_spans(src)   -> [(start, end, qualified_name)] from the head-sha file content
* enclosing_symbol(...)      -> innermost symbol containing a line

The keys of parse_new_line_map() are also exactly the lines GitHub accepts for an
inline comment with side="RIGHT", so the same map validates lines before posting.
"""
from __future__ import annotations

import ast
import hashlib
import re

_HUNK = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def parse_new_line_map(patch: str) -> dict[int, str]:
    lines: dict[int, str] = {}
    n, in_hunk = 0, False
    for raw in patch.splitlines():
        m = _HUNK.match(raw)
        if m:
            n, in_hunk = int(m.group(1)), True
            continue
        if not in_hunk or raw.startswith("\\") or raw.startswith("-"):
            continue  # "\ No newline at end of file" and removed lines have no new-side line
        lines[n] = raw[1:]  # strip the leading "+" or " "
        n += 1
    return lines


def _norm(text: str) -> str:
    return " ".join(text.split())


def _is_meaningful(text: str) -> bool:
    return len(text) >= 4 and any(ch.isalnum() for ch in text)


def anchor_hash(line_map: dict[int, str], line_start: int | None, line_end: int | None = None) -> str | None:
    """Hash the first meaningful line in the flagged range. None means 'no usable anchor'."""
    if line_start is None:
        return None
    for ln in range(line_start, (line_end or line_start) + 1):
        text = _norm(line_map.get(ln, ""))
        if _is_meaningful(text):
            return hashlib.sha256(text.encode()).hexdigest()
    return None


def python_symbol_spans(source: str) -> list[tuple[int, int, str]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    spans: list[tuple[int, int, str]] = []

    def walk(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                name = f"{prefix}{child.name}"
                spans.append((child.lineno, child.end_lineno or child.lineno, name))
                walk(child, name + ".")
            else:
                walk(child, prefix)

    walk(tree, "")
    return spans


def enclosing_symbol(spans: list[tuple[int, int, str]], line: int | None) -> str | None:
    if line is None:
        return None
    hits = [s for s in spans if s[0] <= line <= s[1]]
    return min(hits, key=lambda s: s[1] - s[0])[2] if hits else None


# --- patch-only symbol spans (fallback when no AST payloads are available) -------------
_DEF = re.compile(r"^(\s*)(?:async\s+)?(?:def|function|class)\s+([A-Za-z_$][\w$]*)")
_HUNK_FULL = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@\s*(.*)$")


def _indent(text: str) -> int:
    return len(text[: len(text) - len(text.lstrip())].expandtabs(4))


def patch_symbol_spans(patch: str) -> list[tuple[int, int, str]]:
    """Best-effort (start, end, name) spans using only the patch text.

    (a) def/class lines visible in the hunks, ended by indentation;
    (b) the function context git prints after each '@@' header, covering that hunk.
    The innermost span wins in enclosing_symbol(), so (a) beats (b).
    """
    line_map = parse_new_line_map(patch)
    nums = sorted(line_map)
    spans: list[tuple[int, int, str]] = []
    for i, n in enumerate(nums):
        m = _DEF.match(line_map[n])
        if not m:
            continue
        base, end, prev = _indent(line_map[n]), n, n
        for k in nums[i + 1:]:
            if k != prev + 1:  # gap between hunks
                break
            text = line_map[k]
            if text.strip():
                if _indent(text) <= base:
                    break
                end = k
            prev = k
        spans.append((n, end, m.group(2)))
    for raw in patch.splitlines():
        h = _HUNK_FULL.match(raw)
        if h and h.group(3):
            d = _DEF.match(h.group(3))
            start, count = int(h.group(1)), int(h.group(2) or 1)
            if d and count > 0:
                spans.append((start, start + count - 1, d.group(2)))
    return spans