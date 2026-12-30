"""Rebuild ingestion tables to match the current models.

Revision ID: c27a6f4a8d19
Revises: ba7bbdfe8a95
"""
from typing import Sequence, Union

from alembic import op
import pgvector.sqlalchemy
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision: str = "c27a6f4a8d19"
down_revision: Union[str, Sequence[str], None] = "ba7bbdfe8a95"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("DROP TABLE IF EXISTS code_chunks CASCADE")
    op.execute("DROP TABLE IF EXISTS file_ingestions CASCADE")

    op.create_table(
        "file_ingestions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("repo_name", sa.String(length=255), nullable=False),
        sa.Column("file_path", sa.String(length=1000), nullable=False),
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.Column("file_sha", sa.String(length=64), nullable=False),
        sa.Column("commit_sha", sa.String(length=64), nullable=True),
        sa.Column("content_sha", sa.String(length=64), nullable=False),
        sa.Column("chunker_version", sa.String(length=100), nullable=False),
        sa.Column("embedding_model", sa.String(length=255), nullable=False),
        sa.Column("embedding_config_version", sa.String(length=100), nullable=False),
        sa.Column("status", sa.String(length=20), server_default=sa.text("'pending'"), nullable=False),
        sa.Column("expected_chunk_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("next_chunk_index", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("is_current", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("source IN ('pr_diff', 'full_file')", name="ck_file_ingestion_source"),
        sa.CheckConstraint("status IN ('pending', 'indexing', 'indexed', 'failed')", name="ck_file_ingestion_status"),
        sa.CheckConstraint(
            "expected_chunk_count >= 0 AND next_chunk_index >= 0 "
            "AND next_chunk_index <= expected_chunk_count",
            name="ck_file_ingestion_checkpoint",
        ),
        sa.CheckConstraint(
            "status <> 'indexed' OR next_chunk_index = expected_chunk_count",
            name="ck_file_ingestion_complete_when_indexed",
        ),
        sa.CheckConstraint(
            "NOT is_current OR (source = 'full_file' AND status = 'indexed')",
            name="ck_file_ingestion_current_is_indexed_full_file",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "repo_name",
            "file_path",
            "source",
            "content_sha",
            "chunker_version",
            "embedding_model",
            "embedding_config_version",
            name="uq_file_ingestion_version",
        ),
    )
    op.create_index("ix_file_ingestions_repo_path", "file_ingestions", ["repo_name", "file_path"])
    op.create_index("ix_file_ingestions_status", "file_ingestions", ["status"])
    op.create_index(
        "uq_current_full_file_ingestion",
        "file_ingestions",
        ["repo_name", "file_path"],
        unique=True,
        postgresql_where=sa.text("source = 'full_file' AND is_current = true"),
    )

    op.create_table(
        "code_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("ingestion_id", sa.Uuid(), nullable=False),
        sa.Column("repo_name", sa.String(length=255), nullable=False),
        sa.Column("file_path", sa.String(length=1000), nullable=False),
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("file_sha", sa.String(length=64), nullable=False),
        sa.Column("content_sha", sa.String(length=64), nullable=False),
        sa.Column("chunker_version", sa.String(length=100), nullable=False),
        sa.Column("embedding_model", sa.String(length=255), nullable=False),
        sa.Column("embedding_dimensions", sa.Integer(), server_default=sa.text("1024"), nullable=False),
        sa.Column("chunk_text", sa.Text(), nullable=False),
        sa.Column(
            "chunk_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("embedding", pgvector.sqlalchemy.VECTOR(dim=1024), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("source IN ('pr_diff', 'full_file')", name="ck_code_chunk_source"),
        sa.CheckConstraint("chunk_index >= 0", name="ck_code_chunk_index"),
        sa.CheckConstraint("embedding_dimensions = 1024", name="ck_code_chunk_embedding_dimensions"),
        sa.ForeignKeyConstraint(["ingestion_id"], ["file_ingestions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("ingestion_id", "chunk_index", name="uq_ingestion_chunk_index"),
    )
    op.create_index("ix_code_chunks_repo_path", "code_chunks", ["repo_name", "file_path"])
    op.create_index(
        "ix_code_chunks_fts_simple",
        "code_chunks",
        [sa.text("to_tsvector('simple', chunk_text)")],
        postgresql_using="gin",
    )
    op.create_index(
        "code_chunks_embedding_hnsw_idx",
        "code_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 24, "ef_construction": 128},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_table("code_chunks")
    op.drop_index("uq_current_full_file_ingestion", table_name="file_ingestions")
    op.drop_index("ix_file_ingestions_status", table_name="file_ingestions")
    op.drop_index("ix_file_ingestions_repo_path", table_name="file_ingestions")
    op.drop_table("file_ingestions")

    op.create_table(
        "code_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("repo_name", sa.String(length=255), nullable=False),
        sa.Column("file_path", sa.String(length=1000), nullable=False),
        sa.Column("chunk_index", sa.Integer(), nullable=False),
        sa.Column("file_sha", sa.String(length=40), nullable=False),
        sa.Column("chunk_text", sa.Text(), nullable=False),
        sa.Column("embedding", pgvector.sqlalchemy.VECTOR(dim=768), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("source", sa.String(length=20), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "repo_name",
            "file_path",
            "source",
            "chunk_index",
            "file_sha",
            name="uq_repo_file_source_chunk_sha",
        ),
    )
    op.create_index(
        "code_chunks_embedding_hnsw_idx",
        "code_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 24, "ef_construction": 128},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
    op.create_index("ix_code_chunks_file_sha", "code_chunks", ["file_sha"])
    op.create_index("ix_code_chunks_repo_name", "code_chunks", ["repo_name"])
    op.create_index("ix_code_chunks_repo_path", "code_chunks", ["repo_name", "file_path"])
