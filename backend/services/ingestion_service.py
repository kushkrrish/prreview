"""backend/services/ingestion_service.py"""

import logging
from typing import Dict, List, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from backend.integrations.github_client import get_file_content  # fetch head file if not on ChangedFile
from backend.services.chunking_strategies import ChunkPayload, PRDiffASTChunker
from backend.services.embedding_strategies import embedding_service
from backend.services.ingestion_storage import (
    begin_file_ingestion,
    finish_file_ingestion,
    mark_ingestion_failed,
    save_ingestion_chunk,
)

logger = logging.getLogger(__name__)

pr_diff_chunker = PRDiffASTChunker(max_enclosing_chars=4500)


async def ingest_changed_files(
    session: AsyncSession,
    repo_name: str,
    pr_number: int,
    changed_files: list,  # list[ChangedFile] from github_client.py
    installation_id: Optional[int] = None,
    head_sha: Optional[str] = None,
) -> Dict[str, List[ChunkPayload]]:
    """
    For each changed file:
      1. Build Hunk-Anchored AST chunks (expanding diff hunks to their enclosing function/class).
      2. Embed `chunk_payload.chunk_text` (clean post-patch AST code) into pgvector if cache miss.
      3. Return `{file_path: [ChunkPayload, ...]}` so downstream review agents can directly
         read `payload.review_text` (diff + enclosing AST) without re-parsing.
    """
    hits = 0
    misses = 0
    pr_ast_chunks_by_file: Dict[str, List[ChunkPayload]] = {}

    for f in changed_files:
        if not f.patch:
            logger.info("Skipping %s (no patch -- binary, removed, or too large)", f.file_path)
            continue

        # 1. Get the full post-patch file content so Tree-sitter can parse the AST around diff hunks.
        #    Prefer f.content if ChangedFile already populates it; otherwise fetch at head_sha (or f.file_sha).
        head_content: Optional[str] = getattr(f, "content", None)
        if head_content is None and installation_id is not None:
            ref = head_sha or f.file_sha
            try:
                head_content = get_file_content(installation_id, repo_name, f.file_path, ref=ref)
            except Exception as exc:
                logger.warning(
                    "Could not fetch head content for %s (ref=%s); falling back to hunk-only chunking: %s",
                    f.file_path, ref, exc,
                )

        # 2. Run Hunk-Anchored AST Chunking (gracefully falls back to hunk-only if head_content is None)
        payloads = pr_diff_chunker.chunk(
            file_path=f.file_path,
            pr_number=pr_number,
            diff_text=f.patch,
            head_file_content=head_content,
        )
        pr_ast_chunks_by_file[f.file_path] = payloads

        manifest, already_indexed = await begin_file_ingestion(
            session,
            repo_name=repo_name,
            file_path=f.file_path,
            source="pr_diff",
            file_sha=f.file_sha,
            content=f.patch,
            expected_chunk_count=len(payloads),
            commit_sha=head_sha,
        )
        if already_indexed:
            hits += 1
            logger.info("Cache HIT: %s (sha=%s) already indexed, skipping embedding", f.file_path, f.file_sha[:8])
            continue

        misses += 1
        logger.info(
            "Cache MISS: %s (sha=%s) -> %d AST chunk(s) via %s",
            f.file_path, f.file_sha[:8], len(payloads), type(pr_diff_chunker).__name__,
        )

        for idx in range(manifest.next_chunk_index, len(payloads)):
            payload = payloads[idx]
            # Embed clean post-patch AST code so vector similarity matches full_file chunks
            try:
                vector = await embedding_service.get_embedding(payload.chunk_text)
            except Exception as exc:
                await mark_ingestion_failed(session, manifest, exc)
                raise

            await save_ingestion_chunk(
                session,
                manifest,
                chunk_index=idx,
                chunk_text=payload.chunk_text,
                chunk_metadata={
                    "symbol_name": payload.symbol_name,
                    "chunk_type": payload.chunk_type,
                    "start_line": payload.start_line,
                    "end_line": payload.end_line,
                },
                embedding=vector,
            )

        await finish_file_ingestion(session, manifest)
        logger.info("Indexed %d AST chunk(s) for %s", len(payloads), f.file_path)

    logger.info(
        "Ingestion summary for PR #%d: %d file(s) cached (skipped), %d file(s) newly indexed",
        pr_number, hits, misses,
    )
    return pr_ast_chunks_by_file