"""backend/services/retrieval_service.py

Two-stage targeted cross-file retrieval:
  Stage 1: Deterministic AST symbol lookup (exact callers & callees in other files).
  Stage 2: Hybrid pgvector cosine + PostgreSQL lexical search merged via RRF.
  Stage 3: Agent-requested exact symbol / semantic lookups across current full_file
           and this PR's scoped pr_diff chunks (matched by path@file_sha).

Design notes:
* Query vectors reuse pr_diff embeddings ALREADY stored in code_chunks -> zero extra
  embedding API calls in retrieve_context().
* Stage 1 & 2 return only source="full_file" rows OUTSIDE the PR's changed files.
* Stage 3 accepts sources=("pr_diff", "full_file") and scopes pr_diff strictly via
  pr_file_keys ("path@file_sha") so other PRs and older pushes never leak in.
* is_current = true applies to full_file only (pr_diff rows are stored with is_current=false).
* repo_name AND embedding_model are enforced so vector search never mixes model spaces.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import zip_longest
import logging
import math
from pathlib import Path
import re
from typing import Iterable, Protocol, Sequence

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.context_builder import PatchFile, RetrievedChunk
from backend.models import CodeChunk
from backend.services.context_retrieval import PRSymbolExtractor
from backend.services.embedding_strategies import embedding_service

logger = logging.getLogger(__name__)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REFUSAL_MARKERS = ("cannot comply", "i'm sorry", "i am sorry", "as an ai")


class ChangedFileLike(Protocol):
    """Matches the ChangedFile objects github_client.py already returns."""
    file_path: str
    file_sha: str


@dataclass(frozen=True)
class RetrievalConfig:
    neighbors_per_query: int = 5      # top candidates per diff chunk after RRF
    vector_candidates: int = 15       # inner pool for pgvector before RRF merge
    lexical_candidates: int = 15      # inner pool for FTS before RRF merge
    max_queries: int = 20             # cap on diff chunks used as queries
    max_results: int = 20             # candidates handed to context_builder
    ef_search: int = 100              # HNSW candidate list size
    rrf_k: int = 60                   # standard RRF smoothing constant
    symbol_match_score: float = 0.95  # high priority score for exact caller/callee matches
    exclude_pr_files: bool = True     # avoid returning chunks from files already in PR
    query_source: str = "pr_diff"
    baseline_source: str = "full_file"


@dataclass(frozen=True)
class EmbeddedReference:
    file_path: str
    content: str
    embedding: Sequence[float]


def rank_similar_references(
    query_embedding: Sequence[float],
    references: Sequence[EmbeddedReference],
    *,
    top_k: int = 4,
    max_chars: int = 2_000,
) -> list[RetrievedChunk]:
    """Rank references by cosine similarity within a strict content budget."""
    query_norm = math.sqrt(sum(value * value for value in query_embedding))
    if query_norm == 0:
        return []

    ranked: list[tuple[float, EmbeddedReference]] = []
    for reference in references:
        ref_norm = math.sqrt(sum(value * value for value in reference.embedding))
        if ref_norm == 0 or len(reference.embedding) != len(query_embedding):
            continue
        similarity = sum(
            left * right for left, right in zip(query_embedding, reference.embedding)
        ) / (query_norm * ref_norm)
        ranked.append((similarity, reference))

    selected: list[RetrievedChunk] = []
    used_chars = 0
    for similarity, reference in sorted(ranked, key=lambda item: item[0], reverse=True):
        if len(selected) >= top_k:
            break
        content = reference.content[: max_chars - used_chars]
        if not content:
            break
        selected.append(RetrievedChunk(reference.file_path, content, "full_file", similarity))
        used_chars += len(content)
        if used_chars >= max_chars:
            break
    return selected


# --- pure helpers (unit-tested without a database) ---------------------------
def interleave_round_robin(groups: Sequence[Sequence], limit: int) -> list:
    """Take one item from each group in turn, so one huge file cannot use up
    the whole query budget and starve the other files in the PR."""
    merged = [item for row in zip_longest(*groups) for item in row if item is not None]
    return merged[:limit]


def merge_hits(hits: Iterable[RetrievedChunk], max_results: int) -> list[RetrievedChunk]:
    """Same chunk (path, index, source) found by several queries -> keep its best score."""
    best: dict[tuple[str, int, str], RetrievedChunk] = {}
    for h in hits:
        key = (h.file_path, h.chunk_index, h.source)
        if key not in best or h.similarity > best[key].similarity:
            best[key] = h
    return sorted(best.values(), key=lambda h: h.similarity, reverse=True)[:max_results]


def _clean_symbols(symbols: Sequence[str], max_items: int = 20) -> list[str]:
    """Keep only valid identifier tokens so regex and tsquery never receive syntax noise."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for sym in symbols:
        token = sym.strip()
        if _IDENT_RE.match(token) and token not in seen:
            seen.add(token)
            cleaned.append(token)
            if len(cleaned) >= max_items:
                break
    return cleaned


def _normalize_sources(
    sources: Sequence[str] | None,
    source: str | None = None,
) -> list[str]:
    """Support both legacy single `source` and new `sources` sequence."""
    if sources is not None:
        return [s for s in sources if s in ("pr_diff", "full_file")]
    if source is not None and source in ("pr_diff", "full_file"):
        return [source]
    return ["full_file"]


def _is_usable_query(q: str) -> bool:
    low = q.lower()
    if any(m in low for m in _REFUSAL_MARKERS):
        return False
    return bool(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", q))


# --- database access ---------------------------------------------------------
@dataclass(frozen=True)
class _PRQueryItem:
    file_path: str
    embedding: Sequence[float]
    chunk_text: str
    symbols: tuple[str, ...]


async def lookup_symbol(
    session: AsyncSession,
    *,
    repo_name: str,
    symbol: str,
    excluded_files: Sequence[str] = (),
    limit: int = 5,
    source: str | None = None,
    sources: Sequence[str] = ("pr_diff", "full_file"),
    pr_file_keys: Sequence[str] = (),
) -> list[RetrievedChunk]:
    """Stage 3 read-only exact/word-boundary symbol lookup across current full_file
    and this PR's scoped pr_diff chunks (path@file_sha).
    """
    clean = _clean_symbols([symbol], max_items=1)
    if not clean:
        return []
    sym = clean[0]
    active_sources = _normalize_sources(sources if source is None else None, source)
    if not active_sources:
        return []

    bounded_limit = max(1, min(limit, 30))
    pattern = rf"\m{re.escape(sym)}\M"
    # PostgreSQL regex word boundary is \M (not \b, which means backspace in Postgres).
    def_pattern = rf"(^|\n)\s*(async\s+def|def|class)\s+{re.escape(sym)}\M"

    sql = text("""
        SELECT cc.file_path, cc.chunk_index, cc.chunk_text, cc.source
        FROM code_chunks cc
        JOIN file_ingestions fi ON fi.id = cc.ingestion_id
        WHERE cc.repo_name = :repo_name
          AND cc.source = ANY(:sources)
          AND fi.status = 'indexed'
          AND (
              (cc.source = 'full_file' AND fi.is_current = true)
              OR (
                  cc.source = 'pr_diff'
                  AND (cc.file_path || '@' || cc.file_sha) = ANY(:pr_file_keys)
              )
          )
          AND NOT (cc.file_path = ANY(:excluded_files))
          AND cc.chunk_text ~ :pattern
        ORDER BY
            CASE WHEN cc.chunk_text ~ :def_pattern THEN 0 ELSE 1 END,
            CASE WHEN cc.source = 'pr_diff' THEN 0 ELSE 1 END,
            cc.file_path,
            cc.chunk_index
        LIMIT :limit
    """)
    rows = (
        await session.execute(
            sql,
            {
                "repo_name": repo_name,
                "sources": active_sources,
                "pr_file_keys": list(pr_file_keys),
                "excluded_files": list(excluded_files),
                "pattern": pattern,
                "def_pattern": def_pattern,
                "limit": bounded_limit,
            },
        )
    ).all()
    return [
        RetrievedChunk(
            file_path=r.file_path,
            content=r.chunk_text,
            source=r.source,  # type: ignore[arg-type]
            similarity=0.95 if re.search(def_pattern.replace(r"\M", r"\b"), r.chunk_text, re.M) else 0.85,
            chunk_index=r.chunk_index,
        )
        for r in rows
    ]


async def search_codebase(
    session: AsyncSession,
    *,
    repo_name: str,
    query_text: str,
    excluded_files: Sequence[str] = (),
    top_k: int = 5,
    source: str | None = None,
    sources: Sequence[str] = ("pr_diff", "full_file"),
    pr_file_keys: Sequence[str] = (),
) -> list[RetrievedChunk]:
    """Stage 3 read-only hybrid (pgvector + FTS RRF) lookup across current full_file
    and this PR's scoped pr_diff chunks.
    """
    cleaned_q = query_text.strip()
    if not cleaned_q or not _is_usable_query(cleaned_q):
        return []
    active_sources = _normalize_sources(sources if source is None else None, source)
    if not active_sources:
        return []

    bounded_k = max(1, min(top_k, 16))
    cfg = RetrievalConfig(
        neighbors_per_query=bounded_k,
        vector_candidates=max(12, bounded_k * 3),
        lexical_candidates=max(12, bounded_k * 3),
        max_results=bounded_k,
        baseline_source=active_sources[0],
    )
    query_vector = await embedding_service.get_embedding(
        cleaned_q,
        input_type="query",
        session=session,
    )
    tokens = _clean_symbols(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", cleaned_q), max_items=12)
    async with session.begin_nested():
        await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(cfg.ef_search)}"))
        return await _hybrid_nearest(
            session=session,
            repo_name=repo_name,
            vector=query_vector,
            symbols=tokens,
            excluded_files=list(excluded_files),
            preferred_ext="",
            cfg=cfg,
            sources=active_sources,
            pr_file_keys=pr_file_keys,
        )


async def _load_query_items(
    session: AsyncSession,
    repo_name: str,
    changed_files: Sequence[ChangedFileLike],
    cfg: RetrievalConfig,
) -> list[_PRQueryItem]:
    """Loads stored pr_diff embeddings + AST chunk text + extracted symbols per chunk."""
    per_file: list[list[_PRQueryItem]] = []
    for f in changed_files:
        rows = await session.execute(
            select(CodeChunk.embedding, CodeChunk.chunk_text)
            .where(
                CodeChunk.repo_name == repo_name,
                CodeChunk.file_path == f.file_path,
                CodeChunk.file_sha == f.file_sha,
                CodeChunk.source == cfg.query_source,
                CodeChunk.embedding_model == embedding_service.model_name,
                CodeChunk.embedding.is_not(None),
            )
            .order_by(CodeChunk.chunk_index)
        )
        items: list[_PRQueryItem] = []
        for emb, c_text in rows.all():
            syms = PRSymbolExtractor.extract_symbols(f.file_path, c_text)
            ordered_syms = tuple(_clean_symbols(sorted(syms["defined"] | syms["referenced"]), max_items=25))
            items.append(
                _PRQueryItem(
                    file_path=f.file_path,
                    embedding=emb,
                    chunk_text=c_text,
                    symbols=ordered_syms,
                )
            )
        per_file.append(items)
    return interleave_round_robin(per_file, cfg.max_queries)


# Stage 1: exact caller/callee lookup
async def _symbol_graph_lookup(
    session: AsyncSession,
    repo_name: str,
    symbols: Sequence[str],
    excluded_files: list[str],
    cfg: RetrievalConfig,
) -> list[RetrievedChunk]:
    """Stage 1: Deterministic caller/callee lookup across current baseline full_file chunks."""
    valid_syms = _clean_symbols(symbols, max_items=20)
    if not valid_syms:
        return []

    pattern = r"\m(" + "|".join(re.escape(s) for s in valid_syms) + r")\M"
    sql = text("""
        SELECT cc.file_path, cc.chunk_index, cc.chunk_text, cc.source
        FROM code_chunks cc
        JOIN file_ingestions fi ON fi.id = cc.ingestion_id
        WHERE cc.repo_name = :repo_name
          AND cc.source = :baseline_source
          AND fi.is_current = true
          AND fi.status = 'indexed'
          AND NOT (cc.file_path = ANY(:excluded_files))
          AND cc.chunk_text ~ :pattern
        ORDER BY cc.file_path, cc.chunk_index
        LIMIT :limit
    """)
    rows = (
        await session.execute(
            sql,
            {
                "repo_name": repo_name,
                "baseline_source": cfg.baseline_source,
                "excluded_files": excluded_files,
                "pattern": pattern,
                "limit": cfg.neighbors_per_query,
            },
        )
    ).all()
    logger.info(
        "Stage 1: %d symbol(s) -> %d candidate chunk(s) via exact caller/callee lookup",
        len(valid_syms),
        len(rows),
    )
    return [
        RetrievedChunk(
            file_path=r.file_path,
            content=r.chunk_text,
            source=r.source,  # type: ignore[arg-type]
            similarity=cfg.symbol_match_score,
            chunk_index=r.chunk_index,
        )
        for r in rows
    ]


async def _hybrid_nearest(
    session: AsyncSession,
    repo_name: str,
    vector: Sequence[float],
    symbols: Sequence[str],
    excluded_files: list[str],
    preferred_ext: str,
    cfg: RetrievalConfig,
    *,
    sources: Sequence[str] | None = None,
    pr_file_keys: Sequence[str] = (),
) -> list[RetrievedChunk]:
    """
    Stage 2: Hybrid pgvector cosine distance + PostgreSQL 'simple' full-text search
    merged via Reciprocal Rank Fusion (RRF), scoped to the active Voyage embedding model.
    """
    active_sources = _normalize_sources(sources, cfg.baseline_source)
    valid_syms = _clean_symbols(symbols, max_items=15)
    lex_query = " OR ".join(valid_syms) if valid_syms else ""
    vector_literal = "[" + ",".join(str(float(v)) for v in vector) + "]"
    active_model = embedding_service.model_name

    sql = text("""
        WITH vector_hits AS (
            SELECT
                cc.file_path,
                cc.chunk_index,
                cc.chunk_text,
                cc.source,
                1.0 - (cc.embedding <=> CAST(:qvec AS vector)) AS cosine_sim,
                ROW_NUMBER() OVER (ORDER BY cc.embedding <=> CAST(:qvec AS vector)) AS v_rank
            FROM code_chunks cc
            JOIN file_ingestions fi ON fi.id = cc.ingestion_id
            WHERE cc.repo_name = :repo_name
              AND cc.source = ANY(:sources)
              AND cc.embedding_model = :embedding_model
              AND cc.embedding IS NOT NULL
              AND fi.status = 'indexed'
              AND (
                  (cc.source = 'full_file' AND fi.is_current = true)
                  OR (
                      cc.source = 'pr_diff'
                      AND (cc.file_path || '@' || cc.file_sha) = ANY(:pr_file_keys)
                  )
              )
              AND NOT (cc.file_path = ANY(:excluded_files))
            ORDER BY cc.embedding <=> CAST(:qvec AS vector)
            LIMIT :v_limit
        ),
        lexical_hits AS (
            SELECT
                cc.file_path,
                cc.chunk_index,
                cc.chunk_text,
                cc.source,
                ROW_NUMBER() OVER (
                    ORDER BY ts_rank_cd(
                        to_tsvector('simple', cc.chunk_text),
                        websearch_to_tsquery('simple', :lex_q)
                    ) DESC
                ) AS l_rank
            FROM code_chunks cc
            JOIN file_ingestions fi ON fi.id = cc.ingestion_id
            WHERE cc.repo_name = :repo_name
              AND cc.source = ANY(:sources)
              AND fi.status = 'indexed'
              AND (
                  (cc.source = 'full_file' AND fi.is_current = true)
                  OR (
                      cc.source = 'pr_diff'
                      AND (cc.file_path || '@' || cc.file_sha) = ANY(:pr_file_keys)
                  )
              )
              AND NOT (cc.file_path = ANY(:excluded_files))
              AND :lex_q != ''
              AND to_tsvector('simple', cc.chunk_text) @@ websearch_to_tsquery('simple', :lex_q)
            LIMIT :l_limit
        )
        SELECT
            COALESCE(v.file_path, l.file_path) AS file_path,
            COALESCE(v.chunk_index, l.chunk_index) AS chunk_index,
            COALESCE(v.chunk_text, l.chunk_text) AS chunk_text,
            COALESCE(v.source, l.source) AS source,
            COALESCE(v.cosine_sim, 0.0) AS cosine_sim,
            (
                COALESCE(1.0 / (:rrf_k + v.v_rank), 0.0) +
                COALESCE(1.0 / (:rrf_k + l.l_rank), 0.0)
            ) AS rrf_score
        FROM vector_hits v
        FULL OUTER JOIN lexical_hits l
          ON v.file_path = l.file_path
         AND v.chunk_index = l.chunk_index
         AND v.source = l.source
        ORDER BY rrf_score DESC
        LIMIT :top_k
    """)

    rows = (
        await session.execute(
            sql,
            {
                "repo_name": repo_name,
                "sources": active_sources,
                "pr_file_keys": list(pr_file_keys),
                "embedding_model": active_model,
                "excluded_files": excluded_files,
                "qvec": vector_literal,
                "v_limit": cfg.vector_candidates,
                "lex_q": lex_query,
                "l_limit": cfg.lexical_candidates,
                "rrf_k": cfg.rrf_k,
                "top_k": cfg.neighbors_per_query,
            },
        )
    ).all()

    results: list[RetrievedChunk] = []
    for r in rows:
        hybrid_boost = min(0.15, float(r.rrf_score) * 3.0)
        ext_bonus = 0.02 if preferred_ext and Path(r.file_path).suffix.lower() == preferred_ext else 0.0
        effective_score = min(0.94, float(r.cosine_sim) + hybrid_boost + ext_bonus)

        results.append(
            RetrievedChunk(
                file_path=r.file_path,
                content=r.chunk_text,
                source=r.source,  # type: ignore[arg-type]
                similarity=effective_score,
                chunk_index=r.chunk_index,
            )
        )
    return results


async def retrieve_context(
    session: AsyncSession,
    *,
    repo_name: str,
    changed_files: Sequence[ChangedFileLike],
    config: RetrievalConfig | None = None,
) -> list[RetrievedChunk]:
    """
    Runs Stage 1 (Symbol Caller/Callee Lookup) + Stage 2 (Hybrid Vector + Lexical RRF).
    Never raises: on failure the review proceeds without external reference context.
    """
    cfg = config or RetrievalConfig()
    excluded_files = [f.file_path for f in changed_files] if cfg.exclude_pr_files else []

    try:
        async with session.begin_nested():
            query_items = await _load_query_items(session, repo_name, changed_files, cfg)
            if not query_items:
                logger.info("No stored diff embeddings for %s; skipping retrieval", repo_name)
                return []

            await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(cfg.ef_search)}"))

            hits: list[RetrievedChunk] = []

            # Stage 1: Collect unique symbols across all changed chunks for exact caller/callee lookup
            logger.info("stage 1 running")
            all_symbols = _clean_symbols(
                sorted({sym for item in query_items for sym in item.symbols}),
                max_items=20,
            )
            hits.extend(
                await _symbol_graph_lookup(session, repo_name, all_symbols, excluded_files, cfg)
            )
            logger.info("stage 1 ends")

            # Stage 2: Per-chunk Hybrid Search (pgvector + FTS RRF)
            for item in query_items:
                ext = Path(item.file_path).suffix.lower()
                hits.extend(
                    await _hybrid_nearest(
                        session=session,
                        repo_name=repo_name,
                        vector=item.embedding,
                        symbols=item.symbols,
                        excluded_files=excluded_files,
                        preferred_ext=ext,
                        cfg=cfg,
                    )
                )

            merged = merge_hits(hits, cfg.max_results)
            logger.info(
                "Retrieval: %d quer(ies), %d symbol(s) -> %d candidate chunk(s)",
                len(query_items),
                len(all_symbols),
                len(merged),
            )
            return merged
    except Exception:  # noqa: BLE001
        logger.exception("Retrieval failed for %s; continuing without reference context", repo_name)
        return []


async def retrieve_context_for_patch(
    session: AsyncSession,
    *,
    repo_name: str,
    patch_file: PatchFile,
    config: RetrievalConfig | None = None,
) -> list[RetrievedChunk]:
    """Run Stage 1 (exact symbol lookup) + Stage 2 (hybrid RRF) for one patch chunk."""
    if not patch_file.patch:
        return []
    cfg = config or RetrievalConfig(neighbors_per_query=4, max_results=8)
    excluded_files = [patch_file.path] if cfg.exclude_pr_files else []
    try:
        query_vector = await embedding_service.get_embedding(
            patch_file.patch,
            input_type="query",
            session=session,
        )
        syms = PRSymbolExtractor.extract_symbols(patch_file.path, patch_file.patch)
        ordered_syms = _clean_symbols(sorted(syms["defined"] | syms["referenced"]), max_items=15)

        async with session.begin_nested():
            await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(cfg.ef_search)}"))
            hits: list[RetrievedChunk] = []
            # Stage 1: Exact caller/callee lookup
            hits.extend(
                await _symbol_graph_lookup(session, repo_name, ordered_syms, excluded_files, cfg)
            )
            # Stage 2: Hybrid pgvector + FTS RRF
            hits.extend(
                await _hybrid_nearest(
                    session=session,
                    repo_name=repo_name,
                    vector=query_vector,
                    symbols=ordered_syms,
                    excluded_files=excluded_files,
                    preferred_ext=Path(patch_file.path).suffix.lower(),
                    cfg=cfg,
                )
            )
            candidates = merge_hits(hits, cfg.max_results)
            logger.info(
                "Retrieval candidates for %s (excluded=%s, syms=%s): %s",
                patch_file.path,
                excluded_files,
                ordered_syms,
                [(c.file_path, c.chunk_index, c.source, round(c.similarity, 4)) for c in candidates],
            )
            return candidates
    except Exception:  # noqa: BLE001 - retrieval must not block a review
        logger.exception("Chunk retrieval failed for %s", patch_file.path)
        return []
