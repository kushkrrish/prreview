import asyncio
from types import SimpleNamespace

from evals import eval_retrieval


def test_embed_texts_uses_project_query_embedding_service(monkeypatch):
    session = object()
    expected_vectors = [[0.1, 0.2]]
    seen = {}

    async def get_embeddings_batch(texts, *, input_type, session):
        seen.update(texts=texts, input_type=input_type, session=session)
        return expected_vectors

    monkeypatch.setattr(
        "backend.services.embedding_strategies.embedding_service",
        SimpleNamespace(get_embeddings_batch=get_embeddings_batch),
    )

    vectors = asyncio.run(eval_retrieval._embed_texts(session, ["query text"]))

    assert vectors == expected_vectors
    assert seen == {
        "texts": ["query text"],
        "input_type": "query",
        "session": session,
    }


def test_fetch_retrieved_paths_uses_indexed_hybrid_retriever(monkeypatch):
    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def execute(self, statement):
            assert str(statement) == "SET TRANSACTION READ ONLY"

        async def rollback(self):
            pass

    fake_session = FakeSession()
    changed_files = [SimpleNamespace(file_path="src/changed.py", file_sha="abc")]
    retrieved_chunks = [
        SimpleNamespace(file_path="src/reference.py"),
        SimpleNamespace(file_path="src/reference.py"),
        SimpleNamespace(file_path="src/other.py"),
    ]
    seen = {}

    async def retrieve_context(session, *, repo_name, changed_files, config):
        seen.update(
            session=session,
            repo_name=repo_name,
            changed_files=changed_files,
            max_results=config.max_results,
        )
        return retrieved_chunks

    monkeypatch.setattr(eval_retrieval, "_installation_id", lambda: 123)
    monkeypatch.setattr(
        eval_retrieval,
        "get_pr_files",
        lambda installation_id, repo, pr_number: changed_files,
    )
    monkeypatch.setattr(
        eval_retrieval,
        "AsyncSessionLocal",
        lambda: fake_session,
    )
    monkeypatch.setattr(
        "backend.services.retrieval_service.retrieve_context",
        retrieve_context,
    )

    paths, _ = asyncio.run(
        eval_retrieval.fetch_retrieved_paths("owner/repo", 17, top_k=2)
    )

    assert paths == ["src/reference.py", "src/other.py"]
    assert seen == {
        "session": fake_session,
        "repo_name": "owner/repo",
        "changed_files": changed_files,
        "max_results": 2,
    }
