"""backend/services/full_repo_ingestion.py"""

import logging

from sqlalchemy.ext.asyncio import AsyncSession

from backend.integrations.github_client import get_all_repo_files
from backend.services.chunking_strategies import FullRepoASTChunker
from backend.services.embedding_strategies import embedding_service
from backend.services.ingestion_storage import (
    begin_file_ingestion,
    finish_file_ingestion,
    mark_ingestion_failed,
    save_ingestion_chunk,
)

logger = logging.getLogger(__name__)

# Instantiate once; parses Python, JS, TS, TSX via Tree-sitter with clean fallback
full_repo_chunker = FullRepoASTChunker(max_chunk_chars=3200)


async def ingest_full_repo(
    session: AsyncSession, installation_id: int, repo_full_name: str
) -> None:
    """
    Baseline scan: splits every file in the repo's default branch along AST
    boundaries (functions, methods with class/import headers, classes) and
    stores embeddings tagged source='full_file'.
    """
    files = get_all_repo_files(installation_id, repo_full_name)
    hits = 0
    misses = 0

    for f in files:
        ast_chunks = full_repo_chunker.chunk(f.file_path, f.content)
        manifest, already_indexed = await begin_file_ingestion(
            session,
            repo_name=repo_full_name,
            file_path=f.file_path,
            source="full_file",
            file_sha=f.file_sha,
            content=f.content,
            expected_chunk_count=len(ast_chunks),
        )
        if already_indexed:
            hits += 1
            continue

        misses += 1

        for idx in range(manifest.next_chunk_index, len(ast_chunks)):
            chunk_payload = ast_chunks[idx]
            try:
                vector = await embedding_service.get_embedding(chunk_payload.chunk_text)
            except Exception as exc:
                await mark_ingestion_failed(session, manifest, exc)
                raise

            await save_ingestion_chunk(
                session,
                manifest,
                chunk_index=idx,
                chunk_text=chunk_payload.chunk_text,
                chunk_metadata={
                    "symbol_name": chunk_payload.symbol_name,
                    "chunk_type": chunk_payload.chunk_type,
                    "start_line": chunk_payload.start_line,
                    "end_line": chunk_payload.end_line,
                },
                embedding=vector,
            )

        await finish_file_ingestion(session, manifest)
        logger.info("Full-repo AST scan: indexed %d chunk(s) for %s", len(ast_chunks), f.file_path)

    logger.info(
        "Full-repo scan summary for %s: %d file(s) cached, %d file(s) newly indexed",
        repo_full_name,
        hits,
        misses,
    )