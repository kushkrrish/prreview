import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

from sqlalchemy.dialects import postgresql

from backend.services.ingestion_storage import save_ingestion_chunk


class IngestionStorageTests(unittest.IsolatedAsyncioTestCase):
    async def test_chunk_insert_uses_manifest_constraint_and_required_fields(self):
        session = SimpleNamespace(execute=AsyncMock(), commit=AsyncMock())
        manifest = SimpleNamespace(
            id=uuid4(),
            repo_name="acme/api",
            file_path="src/example.py",
            source="pr_diff",
            file_sha="abc123",
            content_sha="content-sha",
            chunker_version="ast-v1",
            embedding_model="voyage-code-4",
            next_chunk_index=0,
        )

        await save_ingestion_chunk(
            session,
            manifest,
            chunk_index=0,
            chunk_text="def example(): pass",
            chunk_metadata={"symbol_name": "example"},
            embedding=[0.0] * 1024,
        )

        statement = session.execute.await_args.args[0]
        sql = str(statement.compile(dialect=postgresql.dialect()))
        self.assertIn("ON CONFLICT ON CONSTRAINT uq_ingestion_chunk_index DO NOTHING", sql)
        self.assertIn("ingestion_id", sql)
        self.assertIn("content_sha", sql)
        self.assertEqual(manifest.next_chunk_index, 1)
        session.commit.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
