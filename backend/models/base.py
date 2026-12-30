import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
    BigInteger,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from backend.settings import settings

# Single source of truth for vector width (e.g., 1024 for Voyage voyage-code-4)
EMBEDDING_DIM: int = int(settings.EMBEDDING_DIMENSIONS)


class Base(DeclarativeBase):
    pass


# ============================================================
# 1. Relational Lane: Master Pull Request Tracking
# ============================================================

from sqlalchemy import DateTime, Integer, String, UniqueConstraint, func

class PR(Base):
    __tablename__ = "prs"
    __table_args__ = (
        UniqueConstraint("repo_name", "github_pr_id", name="uq_prs_repo_pr"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    github_pr_id: Mapped[int] = mapped_column(
        Integer,
        index=True,
        nullable=False,
    )

    repo_name: Mapped[str] = mapped_column(
        String(255),
        index=True,
        nullable=False,
    )

    title: Mapped[str] = mapped_column(String(500), nullable=False)
    author: Mapped[str] = mapped_column(String(100), nullable=False)

    status: Mapped[str] = mapped_column(
        String(50),
        default="pending",
        nullable=False,
    )

    review_started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    review_head_sha: Mapped[Optional[str]] = mapped_column(
        String(40),
        nullable=True,
    )

    last_reviewed_sha: Mapped[Optional[str]] = mapped_column(
        String(40),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    findings: Mapped[List["Finding"]] = relationship(
        "Finding",
        back_populates="pr",
        cascade="all, delete-orphan",
    )

    events: Mapped[List["AgentEvent"]] = relationship(
        "AgentEvent",
        back_populates="pr",
        cascade="all, delete-orphan",
    )



# ============================================================
# 2. Relational Lane: AI Review Comments
# ============================================================
class Finding(Base):
    __tablename__ = "findings"
    __table_args__ = (
        UniqueConstraint("pr_id", "fingerprint", name="uq_findings_pr_fingerprint"),
        Index("ix_findings_pr_status", "pr_id", "status"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    pr_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("prs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    file_path: Mapped[str] = mapped_column(
        String(1000),
        nullable=False,
    )

    line_number: Mapped[Optional[int]] = mapped_column(
        Integer,
        nullable=True,
    )

    severity: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    category: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    comment: Mapped[str] = mapped_column(Text, nullable=False)

    # Code-anchored deduplication & reconciliation fields
    fingerprint: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
    )

    anchor_hash: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
    )

    enclosing_symbol: Mapped[Optional[str]] = mapped_column(
        String(300),
        nullable=True,
    )

    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        server_default="open",
    )  # open | resolved | dismissed | pending_post

    missed_runs: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        server_default="0",
    )

    first_seen_sha: Mapped[Optional[str]] = mapped_column(
        String(40),
        nullable=True,
    )

    last_seen_sha: Mapped[Optional[str]] = mapped_column(
        String(40),
        nullable=True,
    )

    github_comment_id: Mapped[Optional[int]] = mapped_column(
        BigInteger,
        nullable=True,
    )

    merged_from: Mapped[Optional[list]] = mapped_column(
        JSONB,
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    pr: Mapped["PR"] = relationship(
        "PR",
        back_populates="findings",
    )
# ============================================================
# 3. Ingestion Manifest: One processed file representation
# ============================================================

class FileIngestion(Base):
    __tablename__ = "file_ingestions"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    repo_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    file_path: Mapped[str] = mapped_column(
        String(1000),
        nullable=False,
    )

    # pr_diff = changed content from a pull request
    # full_file = complete file content from a repository commit
    source: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    # Git blob SHA for the exact file content fetched from GitHub.
    # String(64) supports SHA-1 (40 chars) and SHA-256 (64 chars).
    file_sha: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    # Commit from which this representation was obtained.
    # For PR diffs this can be the PR head commit; for baseline files,
    # it should be the commit used for the repository snapshot.
    commit_sha: Mapped[Optional[str]] = mapped_column(
        String(64),
        nullable=True,
    )

    # SHA-256 of the exact string passed to the chunker:
    # patch text for pr_diff, complete file text for full_file.
    content_sha: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    # Bump this whenever the chunking algorithm or its relevant
    # configuration changes (e.g., "ast-v1").
    chunker_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Exact embedding model identifier used for this ingestion (e.g., "voyage-code-4").
    embedding_model: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    # Bump this when embedding settings that affect vectors change (e.g., "dim-1024-v1").
    embedding_config_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # pending -> indexing -> indexed / failed
    status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
        server_default=text("'pending'"),
    )

    # Set after deterministic chunking has completed.
    expected_chunk_count: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )

    # Sequential checkpoint: all chunks with index < this value
    # have been committed successfully.
    next_chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
        server_default=text("0"),
    )

    # Used only for the active full-file baseline of a repository path.
    # A new version becomes current only after all its chunks are stored.
    is_current: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
        server_default=text("false"),
    )

    error_message: Mapped[Optional[str]] = mapped_column(
        Text,
        nullable=True,
    )

    started_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    completed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    # One manifest owns all chunks generated from this exact input
    # and processing configuration.
    chunks: Mapped[List["CodeChunk"]] = relationship(
        "CodeChunk",
        back_populates="ingestion",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    __table_args__ = (
        UniqueConstraint(
            "repo_name",
            "file_path",
            "source",
            "content_sha",
            "chunker_version",
            "embedding_model",
            "embedding_config_version",
            name="uq_file_ingestion_version",
        ),
        CheckConstraint(
            "source IN ('pr_diff', 'full_file')",
            name="ck_file_ingestion_source",
        ),
        CheckConstraint(
            "status IN ('pending', 'indexing', 'indexed', 'failed')",
            name="ck_file_ingestion_status",
        ),
        CheckConstraint(
            "expected_chunk_count >= 0 AND next_chunk_index >= 0 "
            "AND next_chunk_index <= expected_chunk_count",
            name="ck_file_ingestion_checkpoint",
        ),
        CheckConstraint(
            "status <> 'indexed' OR next_chunk_index = expected_chunk_count",
            name="ck_file_ingestion_complete_when_indexed",
        ),
        CheckConstraint(
            "NOT is_current OR (source = 'full_file' AND status = 'indexed')",
            name="ck_file_ingestion_current_is_indexed_full_file",
        ),
        Index(
            "ix_file_ingestions_repo_path",
            "repo_name",
            "file_path",
        ),
        Index(
            "ix_file_ingestions_status",
            "status",
        ),
        Index(
            "uq_current_full_file_ingestion",
            "repo_name",
            "file_path",
            unique=True,
            postgresql_where=text("source = 'full_file' AND is_current = true"),
        ),
    )


# ============================================================
# 4. Vector Lane: Code Chunks Scoped Per Repository
# ============================================================

class CodeChunk(Base):
    __tablename__ = "code_chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    # Connects every chunk to the exact ingestion/file version
    # from which it was generated.
    ingestion_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("file_ingestions.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Denormalized fields make repository/file filtering easier.
    repo_name: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    file_path: Mapped[str] = mapped_column(
        String(1000),
        nullable=False,
    )

    source: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    chunk_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    file_sha: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    content_sha: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
    )

    chunker_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Provenance for this specific vector.
    embedding_model: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    embedding_dimensions: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=EMBEDDING_DIM,
        server_default=text(str(EMBEDDING_DIM)),
    )

    chunk_text: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Examples: PR number, hunk header, line range, symbol name, chunk_type.
    chunk_metadata: Mapped[Dict[str, Any]] = mapped_column(
        JSONB,
        nullable=False,
        default=dict,
        server_default=text("'{}'::jsonb"),
    )

    # Bound dynamically to EMBEDDING_DIM (e.g. 1024 for Voyage voyage-code-4).
    embedding: Mapped[Optional[List[float]]] = mapped_column(
        Vector(EMBEDDING_DIM),
        nullable=True,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    ingestion: Mapped["FileIngestion"] = relationship(
        "FileIngestion",
        back_populates="chunks",
    )

    __table_args__ = (
        UniqueConstraint(
            "ingestion_id",
            "chunk_index",
            name="uq_ingestion_chunk_index",
        ),
        CheckConstraint(
            "source IN ('pr_diff', 'full_file')",
            name="ck_code_chunk_source",
        ),
        CheckConstraint(
            "chunk_index >= 0",
            name="ck_code_chunk_index",
        ),
        CheckConstraint(
            f"embedding_dimensions = {EMBEDDING_DIM}",
            name="ck_code_chunk_embedding_dimensions",
        ),
        Index(
            "ix_code_chunks_repo_path",
            "repo_name",
            "file_path",
        ),
        # GIN index for Stage 2 BM25/FTS lexical hybrid retrieval
        Index(
            "ix_code_chunks_fts_simple",
            text("to_tsvector('simple', chunk_text)"),
            postgresql_using="gin",
        ),
        # HNSW index for approximate nearest-neighbor search.
        Index(
            "code_chunks_embedding_hnsw_idx",
            embedding,
            postgresql_using="hnsw",
            postgresql_with={
                "m": 24,
                "ef_construction": 128,
            },
            postgresql_ops={
                "embedding": "vector_cosine_ops",
            },
        ),
    )


# ============================================================
# 5. Time-Series Lane: Agent Audit Logs
# ============================================================

class AgentEvent(Base):
    __tablename__ = "agent_events"

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        default=uuid.uuid4,
    )

    pr_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("prs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    event_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    payload: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    pr: Mapped["PR"] = relationship(
        "PR",
        back_populates="events",
    )

    __table_args__ = (
        Index(
            "ix_agent_events_pr_created",
            "pr_id",
            "created_at",
        ),
        Index(
            "agent_events_created_at_brin_idx",
            "created_at",
            postgresql_using="brin",
        ),
    )