"""Persistence helpers for versioned file ingestions and their chunks."""

import hashlib
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import delete, select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models import CodeChunk, FileIngestion
from backend.settings import settings

def _content_sha(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


async def begin_file_ingestion(
    session: AsyncSession,
    *,
    repo_name: str,
    file_path: str,
    source: str,
    file_sha: str,
    content: str,
    expected_chunk_count: int,
    commit_sha: str | None = None,
) -> tuple[FileIngestion, bool]:
    """Create or resume a versioned ingestion; return whether it was already indexed."""
    content_sha = _content_sha(content)
    version = {
        "repo_name": repo_name,
        "file_path": file_path,
        "source": source,
        "content_sha": content_sha,
        "chunker_version": settings.CHUNKER_VERSION,
        "embedding_model": settings.VOYAGE_EMBEDDING_MODEL,
        "embedding_config_version": settings.EMBEDDING_CONFIG_VERSION,
    }

    statement = (
        pg_insert(FileIngestion)
        .values(
            id=uuid4(),
            **version,
            file_sha=file_sha,
            commit_sha=commit_sha,
            status="pending",
            expected_chunk_count=expected_chunk_count,
            next_chunk_index=0,
        )
        .on_conflict_do_nothing(constraint="uq_file_ingestion_version")
        .returning(FileIngestion.id)
    )
    result = await session.execute(statement)
    ingestion_id = result.scalar_one_or_none()

    if ingestion_id is not None:
        manifest = await session.get(FileIngestion, ingestion_id)
    else:
        result = await session.execute(
            select(FileIngestion)
            .where(
                FileIngestion.repo_name == repo_name,
                FileIngestion.file_path == file_path,
                FileIngestion.source == source,
                FileIngestion.content_sha == content_sha,
                FileIngestion.chunker_version == settings.CHUNKER_VERSION,
                FileIngestion.embedding_model == settings.VOYAGE_EMBEDDING_MODEL,
                FileIngestion.embedding_config_version == settings.EMBEDDING_CONFIG_VERSION,
            )
            .with_for_update()
        )
        manifest = result.scalar_one_or_none()

    if manifest is None:
        raise RuntimeError(f"Could not load ingestion manifest for {repo_name}:{file_path}")

    previous_file_sha = manifest.file_sha
    manifest.file_sha = file_sha
    manifest.commit_sha = commit_sha
    if manifest.status == "indexed" and manifest.expected_chunk_count == expected_chunk_count:
        if previous_file_sha != file_sha:
            await session.execute(
                update(CodeChunk)
                .where(CodeChunk.ingestion_id == manifest.id)
                .values(file_sha=file_sha)
            )
        if source == "full_file":
            await activate_full_file_manifest(session, manifest)
        else:
            await session.commit()
        return manifest, True

    if manifest.expected_chunk_count != expected_chunk_count:
        await session.execute(delete(CodeChunk).where(CodeChunk.ingestion_id == manifest.id))
        manifest.next_chunk_index = 0

    manifest.status = "indexing"
    manifest.expected_chunk_count = expected_chunk_count
    manifest.error_message = None
    manifest.started_at = datetime.now(timezone.utc)
    manifest.completed_at = None
    await session.commit()
    return manifest, False


async def save_ingestion_chunk(
    session: AsyncSession,
    manifest: FileIngestion,
    *,
    chunk_index: int,
    chunk_text: str,
    chunk_metadata: dict[str, object],
    embedding: list[float],
) -> None:
    """Persist a chunk using the manifest-based uniqueness constraint."""
    statement = (
        pg_insert(CodeChunk)
        .values(
            id=uuid4(),
            ingestion_id=manifest.id,
            repo_name=manifest.repo_name,
            file_path=manifest.file_path,
            source=manifest.source,
            chunk_index=chunk_index,
            file_sha=manifest.file_sha,
            content_sha=manifest.content_sha,
            chunker_version=manifest.chunker_version,
            embedding_model=manifest.embedding_model,
            embedding_dimensions=settings.EMBEDDING_DIMENSIONS,
            chunk_text=chunk_text,
            chunk_metadata=chunk_metadata,
            embedding=embedding,
        )
        .on_conflict_do_nothing(constraint="uq_ingestion_chunk_index")
    )
    await session.execute(statement)
    manifest.next_chunk_index = chunk_index + 1
    await session.commit()


async def mark_ingestion_failed(
    session: AsyncSession,
    manifest: FileIngestion,
    error: Exception,
) -> None:
    """Persist a failed state after an embedding provider error."""
    ingestion_id = manifest.id
    await session.rollback()
    current = await session.get(FileIngestion, ingestion_id)
    if current is None:
        raise RuntimeError(f"Ingestion manifest {ingestion_id} disappeared after rollback")
    current.status = "failed"
    current.error_message = f"{type(error).__name__}: {error}"
    await session.commit()


async def finish_file_ingestion(session: AsyncSession, manifest: FileIngestion) -> None:
    """Mark a manifest complete and make a completed baseline version current."""
    if manifest.source == "full_file":
        await session.execute(
            update(FileIngestion)
            .where(
                FileIngestion.repo_name == manifest.repo_name,
                FileIngestion.file_path == manifest.file_path,
                FileIngestion.source == "full_file",
                FileIngestion.id != manifest.id,
                FileIngestion.is_current.is_(True),
            )
            .values(is_current=False)
        )
        manifest.is_current = True

    manifest.status = "indexed"
    manifest.next_chunk_index = manifest.expected_chunk_count
    manifest.completed_at = datetime.now(timezone.utc)
    manifest.error_message = None
    await session.commit()


async def activate_full_file_manifest(
    session: AsyncSession,
    manifest: FileIngestion,
) -> None:
    """Restore a cached baseline as current if the repository reverts to it."""
    await session.execute(
        update(FileIngestion)
        .where(
            FileIngestion.repo_name == manifest.repo_name,
            FileIngestion.file_path == manifest.file_path,
            FileIngestion.source == "full_file",
            FileIngestion.id != manifest.id,
            FileIngestion.is_current.is_(True),
        )
        .values(is_current=False)
    )
    manifest.is_current = True
    await session.commit()
