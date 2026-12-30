"""Fan-in merge for specialist findings (pure functions, no backend imports).

1. Free-text categories are mapped to a small stable family set.
2. Findings in the same file whose line ranges OVERLAP are merged when they are in
   the same family (or their summaries are similar enough). Different families on the
   same lines stay separate, so two distinct bugs are never silently collapsed.
3. The fingerprint uses the family, never the raw LLM wording, and is independent of
   the order parallel agents happened to finish in.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

SIMILARITY_THRESHOLD = 0.35

_FAMILY_RULES = [
    (name, re.compile(rx, re.I))
    for name, rx in [
        ("injection", r"inject|\bsql\b|command|shell|\bxss\b|template|query construction|sanitiz|unescaped"),
        ("authz", r"auth|permission|privilege|access control|\bidor\b|csrf|session"),
        ("secrets", r"secret|credential|api ?key|hardcod|password"),
        ("crypto", r"crypt|\bhash|random|\btls\b|\bssl\b|signature|\bjwt\b"),
        ("resource", r"denial|\bdos\b|resource|unbounded|exhaust|memory|infinite|redos"),
        ("empty_or_null", r"\bzero\b|\bempty\b|\bnull\b|\bnone\b|index|bounds|key ?error|missing key"),
        ("error_handling", r"exception|error handling|swallow|timeout|retry"),
        ("concurrency", r"\brace\b|deadlock|thread|concurren|\block\b"),
        ("data_integrity", r"transaction|rollback|idempot|duplicate|consisten|integrity"),
    ]
]
_STOP = {"the", "and", "when", "with", "for", "that", "this", "can", "may", "not", "are", "from", "which"}


def category_family(category: str | None, summary: str = "") -> str:
    for text in (category or "", summary or ""):
        t = text.replace("_", " ").replace("-", " ")
        for family, rx in _FAMILY_RULES:
            if rx.search(t):
                return family
    return "other"


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower()) if w not in _STOP}


def _similar(a: str, b: str) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= SIMILARITY_THRESHOLD


def _sev(f: Any) -> str:
    return str(getattr(f.severity, "value", f.severity)).lower()


@dataclass
class _Item:
    finding: Any
    raw_category: str
    family: str
    start: int
    end: int
    rank: int
    agent: str

    def key(self):  # deterministic "who is primary" order, independent of arrival order
        return (-self.rank, self.agent, self.start, self.finding.summary)

    def meta(self) -> dict:
        return {
            "agent_type": self.agent,
            "category": self.raw_category,
            "severity": _sev(self.finding),
            "summary": self.finding.summary,
            "line_start": self.finding.line_start,
            "line_end": getattr(self.finding, "line_end", None),
        }


@dataclass
class _Out:
    primary: _Item
    anchor_line: int | None
    anchor_hash: str | None
    symbol: str | None
    members: list = field(default_factory=list)


def _overlaps(a: _Item, b: _Item) -> bool:
    return a.start >= 0 and b.start >= 0 and a.start <= b.end and b.start <= a.end


def _compatible(a: _Item, b: _Item) -> bool:
    if a.family == b.family and a.family != "other":
        return True
    return _similar(a.finding.summary, b.finding.summary)


def merge_findings(
    findings: Sequence[Any],
    *,
    line_index: Any,
    symbol_spans_by_file: Any,
    identity_fn: Callable[..., tuple],
    severity_rank: Mapping[str, int],
) -> tuple[list[Any], list[str], dict[str, dict]]:
    """Returns (primary findings, parallel fingerprints, identities keyed by fingerprint)."""
    items: list[_Item] = []
    for f in findings:
        raw = getattr(f, "category", None) or str(f.agent_type)
        start = f.line_start if isinstance(f.line_start, int) else -1
        end = getattr(f, "line_end", None)
        end = end if isinstance(end, int) else start
        items.append(
            _Item(f, raw, category_family(raw, f.summary), start, max(start, end),
                  severity_rank.get(_sev(f), 0), str(f.agent_type))
        )
    items.sort(key=lambda i: (i.finding.file_path, i.start, i.end, *i.key()))

    clusters: dict[str, list[list[_Item]]] = {}
    for it in items:
        groups = clusters.setdefault(it.finding.file_path, [])
        for g in groups:
            if any(_overlaps(it, m) and _compatible(it, m) for m in g):
                g.append(it)
                break
        else:
            groups.append([it])

    picked: dict[str, _Out] = {}
    for path, groups in clusters.items():
        for g in groups:
            primary = min(g, key=_Item.key)
            starts = [m.start for m in g if m.start >= 0]
            anchor_line = min(starts) if starts else None
            fp, anchor_hash, symbol = identity_fn(
                file_path=path,
                line_number=anchor_line,
                category=primary.family,
                line_index=line_index,
                symbol_spans_by_file=symbol_spans_by_file,
            )
            members = [m.meta() for m in g]
            if fp in picked:  # two clusters collapsed to one fingerprint
                out = picked[fp]
                out.members.extend(members)
                if primary.key() < out.primary.key():
                    out.primary = primary
            else:
                picked[fp] = _Out(primary, anchor_line, anchor_hash, symbol, members)

    ordered = sorted(
        picked.items(),
        key=lambda kv: (kv[1].primary.finding.file_path, -1 if kv[1].anchor_line is None else kv[1].anchor_line, kv[0]),
    )
    identities = {
        fp: {
            "fingerprint": fp,
            "anchor_hash": o.anchor_hash,
            "enclosing_symbol": o.symbol,
            "category_family": o.primary.family,
            "merged_from": o.members,
        }
        for fp, o in ordered
    }
    return [o.primary.finding for _, o in ordered], [fp for fp, _ in ordered], identities