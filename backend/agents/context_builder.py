"""Build the agent-agnostic part of the prompt ONCE per review run.

Output is a single string (``ReviewContext.shared_prompt``) made of three
delimited blocks: PR METADATA, PR DIFF (with enclosing AST context), and
REFERENCE CONTEXT. Every agent reuses it, so the same prefix can be
prompt-cached across parallel Security / Logic agents.

Retrieval itself (Stage 1 symbol graph + Stage 2 hybrid RRF) lives in
``retrieval_service.py``; this module *selects, trims, and labels*
whatever chunks it is handed.
"""
from __future__ import annotations
import logging
from dataclasses import dataclass, field, replace
import secrets
from typing import TYPE_CHECKING, Literal, Mapping, Sequence
from backend.agents.fingerprint import AnchorInfo

from backend.agents.diff_anchors import parse_new_line_map, patch_symbol_spans, python_symbol_spans

from backend.agents.diff_utils import FileDiff, parse_patch, render_file_diff
logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from backend.services.chunking_strategies import ChunkPayload

REFERENCE_LABEL = "Reference only - do NOT review this code."
MIN_ANCHOR_CHARS = 400  # a file's anchor chunk is clipped to this much rather than dropped
SKIP_REASON_BUDGET = "diff size budget exceeded"  # callers re-batch files skipped for this reason

# --- skip list: burns tokens, produces junk findings -------------------------
_SKIP_NAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "uv.lock",
    "poetry.lock",
    "Cargo.lock",
    "Gemfile.lock",
    "composer.lock",
    "go.sum",
}
_SKIP_SUFFIXES = (
    ".lock", ".min.js", ".min.css", ".map", ".snap", ".pb.go", "_pb2.py",
    ".svg", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf",
    ".woff", ".woff2", ".ttf", ".zip", ".gz",".log", ".pyc",
)
# Never source code, at any depth
_SKIP_DIRS = ("node_modules/", "vendor/", ".git/", "__pycache__/", ".venv/", "venv/")
# Build output only at the repository root. A nested app/build/ or tools/dist/ can be real
# source, so those are no longer skipped. (Add e.g. "frontend/dist/" here if you need it.)
_SKIP_ROOT_DIRS = ("dist/", "build/", "logs/")


@dataclass
class PatchFile:
    """One changed file as returned by GitHub (PyGithub ``File``)."""
    path: str
    patch: str | None  # GitHub omits this for binary or very large diffs
    status: str = "modified"  # added | modified | removed | renamed
    content: str | None = None  # full post-patch file content on PR head

def split_diff_by_file(files: Sequence[PatchFile], *, min_chars: int = 500, max_chars: int = 5_000) -> list[PatchFile]:
    """Split changed files into review-sized patches and drop trivial chunks.

    Pass min_chars=0 to keep tiny patches (a one-line change is still a change).
    """
    chunks: list[PatchFile] = []
    for patch_file in files:
        if not patch_file.patch:
            continue
        if len(patch_file.patch) <= max_chars:
            candidates = [patch_file.patch]
        else:
            candidates = []
            current: list[str] = []
            for line in patch_file.patch.splitlines():
                if line.startswith("@@") and current:
                    candidates.append("\n".join(current))
                    current = []
                current.append(line)
            if current:
                candidates.append("\n".join(current))

        for patch in candidates:
            if len(patch) < min_chars:
                continue
            chunks.append(PatchFile(path=patch_file.path, patch=patch, status=patch_file.status,content=patch_file.content,))
    return chunks


@dataclass
class RetrievedChunk:
    file_path: str
    content: str
    source: Literal["pr_diff", "full_file"]
    similarity: float  # effective relevance score in 0..1
    chunk_index: int = 0


@dataclass
class SkippedFile:
    path: str
    reason: str


@dataclass
class ContextLimits:
    # Starting values. Tune from agent_events data, don't treat as truth.
    max_diff_chars: int = 60_000
    max_ast_chars_per_file: int = 8_000
    max_reference_chars: int = 24_000
    max_chars_per_reference: int = 6_000
    max_references: int = 6
    min_similarity: float = 0.5
    max_description_chars: int = 2_000
    # pr_diff chunks only ever arrive from Stage 3, scoped to this PR's head commit.
    reference_sources: tuple[str, ...] = ("full_file", "pr_diff")


@dataclass
class ReviewContext:
    repo: str
    pr_number: int
    head_sha: str
    files: list[FileDiff]  # files actually sent to the model
    skipped: list[SkippedFile]  # feeds the "what was skipped" line in the summary
    reference_paths: list[str]
    shared_prompt: str
    valid_right_lines: dict[str, set[int]] = field(default_factory=dict)
    line_anchors: dict[str, dict[int, AnchorInfo]] = field(default_factory=dict)
    symbol_spans: dict[str, list[tuple[int, int, str]]] = field(default_factory=dict)
    nonce: str = field(repr=False, default="")


# --------------------------------------------------------------------------- #
def _skip_reason(pf: PatchFile) -> str | None:
    name = pf.path.rsplit("/", 1)[-1]
    if pf.status == "removed":
        return "deleted file"
    if name in _SKIP_NAMES or pf.path.endswith(_SKIP_SUFFIXES):
        return "lockfile / minified / generated / binary type"
    if any(pf.path.startswith(d) or f"/{d}" in pf.path for d in _SKIP_DIRS) or pf.path.startswith(_SKIP_ROOT_DIRS):
        return "vendored or build output directory"
    if not pf.patch:
        return "no patch available (binary or too large for GitHub to return)"
    return None


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit] + "\n... [truncated]"


def _block(name: str, body: str, nonce: str) -> str:
    return f"=====BEGIN {name} [{nonce}]=====\n{body}\n=====END {name} [{nonce}]====="


def wrap_untrusted_content(tag: str, body: str) -> str:
    """Wrap untrusted text in XML and preserve it as literal CDATA."""
    # Split CDATA terminators so untrusted content cannot close its wrapper.
    safe_body = body.replace("]]>", "]]]]><![CDATA[>")
    return f"<{tag}>\n<![CDATA[\n{safe_body}\n]]>\n</{tag}>"


def _merge_same_path(files: Sequence[PatchFile]) -> list[PatchFile]:
    """One PatchFile per path. Hunk chunks of one file are re-joined.

    The context keeps one entry per path (valid lines, anchors, and the agents' own
    path lookups). Two chunks of one file in a single call would overwrite each other and
    findings on the first chunk would be rejected as "outside the visible diff".
    """
    merged: dict[str, PatchFile] = {}
    for pf in files:
        prev = merged.get(pf.path)
        if prev is None:
            merged[pf.path] = pf
        elif prev.patch and pf.patch:
            merged[pf.path] = replace(prev, patch=f"{prev.patch}\n{pf.patch}")
    return list(merged.values())


def _anchors_from_patch(patch: str) -> tuple[set[int], dict[int, AnchorInfo]]:
    """Right-side (head) lines + anchor context straight from the raw unified diff.

    Does not depend on FileDiff internals, so it cannot silently come back empty
    (which made every anchor_hash identical).
    """
    line_map = parse_new_line_map(patch)
    anchors = {
        n: AnchorInfo(
            code_line=text,
            context_before=line_map.get(n - 1, ""),
            context_after=line_map.get(n + 1, ""),
        )
        for n, text in line_map.items()
    }
    return set(line_map), anchors


def _render_file_with_ast(
    fd: FileDiff,
    ast_payloads: Sequence[ChunkPayload] | None,
    max_ast_chars: int,
) -> str:
    """
    Combines the line-numbered unified diff (for exact inline comment line numbers)
    with the enclosing post-patch AST function/class scope (so the LLM sees full logic).
    """
    diff_section = render_file_diff(fd)
    if not ast_payloads:
        return diff_section

    ast_blocks: list[str] = []
    used = 0
    for p in ast_payloads:
        # Only attach AST scope if it actually expanded around a function/class
        if getattr(p, "chunk_type", "") not in ("pr_hunk_ast", "function", "method", "class"):
            continue
        snippet = (
            f"[Enclosing AST Scope: {p.symbol_name} (Lines {p.start_line}-{p.end_line}) - "
            f"context only, comment ONLY on changed diff lines above]\n{p.chunk_text}"
        )
        if used + len(snippet) > max_ast_chars:
            remaining = max_ast_chars - used
            if remaining > 300:
                ast_blocks.append(_clip(snippet, remaining))
            break
        ast_blocks.append(snippet)
        used += len(snippet)

    if not ast_blocks:
        return diff_section

    return f"{diff_section}\n\n--- Enclosing Function/Class Context (Post-Patch) ---\n" + "\n\n".join(ast_blocks)


def select_references(
    chunks: Sequence[RetrievedChunk], limits: ContextLimits
) -> list[RetrievedChunk]:
    """Coverage-first reference selection with no per-file cap; budget governs depth.

    Pass 1 gives every file one anchor chunk (clipped, not dropped, if space is short).
    Pass 2 fills the remaining budget with the best extra chunks from any file.

    Chunks are identified by (path, chunk_index, source): a pr_diff chunk and a full_file
    chunk of the same file can share a chunk_index and are different code.
    """
    ranked = sorted(chunks, key=lambda c: c.similarity, reverse=True)
    eligible: list[RetrievedChunk] = []
    # keyed by chunk so a chunk is logged once, with the reason it was finally dropped
    dropped: dict[tuple[str, int, str], tuple[str, float]] = {}

    for c in ranked:
        key = (c.file_path, c.chunk_index, c.source)
        if c.source not in limits.reference_sources:
            dropped[key] = (f"source:{c.source}", c.similarity)
            continue
        if c.similarity < limits.min_similarity:
            dropped[key] = ("min_similarity", c.similarity)
            continue
        eligible.append(c)

    picked: list[RetrievedChunk] = []
    seen_keys: set[tuple[str, int, str]] = set()
    seen_files: set[str] = set()
    used = 0

    def try_add(c: RetrievedChunk, *, enforce_slot_cap: bool, allow_clip: bool = False) -> bool:
        nonlocal used
        key = (c.file_path, c.chunk_index, c.source)
        if key in seen_keys:
            return False
        if enforce_slot_cap and len(picked) >= limits.max_references:
            dropped[key] = ("max_references", c.similarity)
            return False
        content = _clip(c.content, limits.max_chars_per_reference)
        if not content:
            return False
        if used + len(content) > limits.max_reference_chars:
            remaining = limits.max_reference_chars - used
            if allow_clip and remaining >= MIN_ANCHOR_CHARS:
                content = content[:remaining]
            else:
                dropped[key] = ("budget", c.similarity)
                return False
        seen_keys.add(key)
        seen_files.add(c.file_path)
        dropped.pop(key, None)
        used += len(content)
        picked.append(
            RetrievedChunk(c.file_path, content, c.source, c.similarity, c.chunk_index)
        )
        return True

    # Pass 1: 1 anchor per file so config_loader.py / auth_utils.py aren't starved
    for c in eligible:
        if c.file_path not in seen_files:
            try_add(c, enforce_slot_cap=False, allow_clip=True)

    # Pass 2: extra chunks from any file (no per-file cap; budget decides)
    for c in eligible:
        key = (c.file_path, c.chunk_index, c.source)
        if key in seen_keys or key in dropped:  # already placed, or already failed in pass 1
            continue
        try_add(c, enforce_slot_cap=False)

    logger.info(
        "select_references: in=%d picked=%s used_chars=%d/%d dropped=%s",
        len(chunks),
        [(p.file_path, p.chunk_index, p.source, round(p.similarity, 4)) for p in picked],
        used,
        limits.max_reference_chars,
        [(fp, idx, src, reason, round(sim, 4)) for (fp, idx, src), (reason, sim) in dropped.items()],
    )
    return picked


def _render_references(refs: list[RetrievedChunk], changed_paths: set[str], nonce: str) -> str:
    header = (
        f"{REFERENCE_LABEL} It is a snapshot of the repository's default branch, "
        "so it shows the code as it was BEFORE this PR (and may be slightly "
        "outdated), except entries marked AFTER THIS PR, which are code this PR adds "
        "or changes in another file (head commit). Use it ONLY to check how the "
        "changed code is called or used. Never report findings on it."
    )
    if not refs:
        body = header + "\n\n(no relevant reference code found)"
        return _block(
            "REFERENCE CONTEXT",
            wrap_untrusted_content("reference_context", body),
            nonce,
        )

    parts = [header]
    for i, r in enumerate(refs, 1):
        if r.source == "pr_diff":
            note = "added/changed by this PR in another file - version AFTER THIS PR"
        elif r.file_path in changed_paths:
            note = "a file this PR modifies - this is the version BEFORE the PR"
        else:
            note = "not modified by this PR"
        parts.append(f"--- REFERENCE {i}: {r.file_path} ({note}) ---\n{r.content}\n--- END REFERENCE {i} ---")
    return _block(
        "REFERENCE CONTEXT",
        wrap_untrusted_content("reference_context", "\n\n".join(parts)),
        nonce,
    )


def build_review_context(
    *,
    repo: str,
    pr_number: int,
    head_sha: str,
    title: str,
    description: str | None,
    files: Sequence[PatchFile],
    retrieved: Sequence[RetrievedChunk] = (),
    ast_chunks_by_file: Mapping[str, Sequence[ChunkPayload]] | None = None,
    limits: ContextLimits | None = None,
    nonce: str | None = None,
) -> ReviewContext:
    limits = limits or ContextLimits()
    nonce = nonce or secrets.token_hex(4)

    reviewable: list[FileDiff] = []
    skipped: list[SkippedFile] = []
    rendered: list[str] = []
    used = 0
    valid_right_lines: dict[str, set[int]] = {}
    line_anchors: dict[str, dict[int, AnchorInfo]] = {}
    symbol_spans: dict[str, list[tuple[int, int, str]]] = {}
    for pf in _merge_same_path(files):
        reason = _skip_reason(pf)
        if reason:
            skipped.append(SkippedFile(pf.path, reason))
            continue
        fd = parse_patch(pf.path, pf.patch or "", pf.status)
        if not fd.hunks:
            skipped.append(SkippedFile(pf.path, "empty diff"))
            continue

        file_ast = ast_chunks_by_file.get(pf.path) if ast_chunks_by_file else None
        text = _render_file_with_ast(fd, file_ast, limits.max_ast_chars_per_file)

        if used + len(text) > limits.max_diff_chars:
            skipped.append(SkippedFile(pf.path, SKIP_REASON_BUDGET))
            continue

        used += len(text)
        reviewable.append(fd)
        rendered.append(text)

        valid, anchors = _anchors_from_patch(pf.patch or "")
        if not valid:
            logger.warning("No right-side lines parsed from patch for %s; fingerprints will be weak", pf.path)
        valid_right_lines[pf.path] = valid
        line_anchors[pf.path] = anchors

        spans = [
            (int(p.start_line), int(p.end_line), str(p.symbol_name))
            for p in (file_ast or [])
            if getattr(p, "chunk_type", "") in ("pr_hunk_ast", "function", "method", "class")
            and getattr(p, "symbol_name", None)
            and getattr(p, "start_line", None) is not None
            and getattr(p, "end_line", None) is not None
        ]
        # No AST payloads for this file -> derive spans from the head-commit file, else the patch
        if spans:
            symbol_spans[pf.path] = spans
        elif pf.content and pf.path.endswith(".py"):
            symbol_spans[pf.path] = python_symbol_spans(pf.content) or patch_symbol_spans(pf.patch or "")
        else:
            symbol_spans[pf.path] = patch_symbol_spans(pf.patch or "")

    changed_paths = {f.path for f in reviewable}
    refs = select_references(retrieved, limits)

    metadata = (
        f"Repository: {repo}\nPR #{pr_number}\nHead commit: {head_sha}\n"
        f"Title: {title}\n"
        f"Description:\n{_clip(description or '(none)', limits.max_description_chars)}"
    )
    diff_body = "\n\n".join(rendered) if rendered else "(no reviewable files)"

    shared_prompt = "\n\n".join(
        [
            _block(
                "PR METADATA",
                wrap_untrusted_content("untrusted_pr_metadata", metadata),
                nonce,
            ),
            _block(
                "PR DIFF",
                wrap_untrusted_content("untrusted_pr_diff", diff_body),
                nonce,
            ),
            _render_references(refs, changed_paths, nonce),
        ]
    )
    return ReviewContext(
        repo=repo,
        pr_number=pr_number,
        head_sha=head_sha,
        files=reviewable,
        skipped=skipped,
        reference_paths=[r.file_path for r in refs],
        shared_prompt=shared_prompt,
        valid_right_lines=valid_right_lines,
        line_anchors=line_anchors,
        symbol_spans=symbol_spans,
        nonce=nonce,
    )