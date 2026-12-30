from types import SimpleNamespace

from evals.run_retrieval_eval import _chunk_record


def test_chunk_record_preserves_retrieved_text_for_snapshots():
    record = _chunk_record(
        SimpleNamespace(
            file_path="app/auth.py",
            source="full_file",
            chunk_index=2,
            similarity=0.91,
            content="def check_access():\n    return True",
        )
    )

    assert record["content"] == "def check_access():\n    return True"
    assert record["chars"] == len(record["content"])
