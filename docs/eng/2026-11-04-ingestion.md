# Engineering Log — 4 November 2026

## Topic
PR ingestion, Git SHA, chunking and embedding consistency.

## 1. What I understood

- Git blob SHA is a fingerprint of file content.
- SHA-based caching avoids unnecessary embedding generation.
- Chunking and embedding are separate responsibilities.
- Same embedding dimensions do not guarantee compatible vector spaces.
- `pr_diff` and `full_file` represent different kinds of source content.

## 2. Problems identified in the existing implementation

| Problem | Why it matters |
|---|---|
| Cache hit checks only for one existing chunk | Partial ingestion may be treated as complete |
| Embedding fallback can switch models | Incompatible vectors may enter the same index |
| Sliding window is line-based | It can exceed embedding token limits |
| Chunker version is not stored | New chunking strategies can conflict with old chunks |
| Hunk parser may discard preamble | Some diff context may be lost |

## 3. Changes made

For every change, record:

- File changed:
- Old behavior:
- New behavior:
- Why I made this change:
- Tests added:
- Commit hash:

## 4. Mistakes and lessons

### Mistake 1
What I initially believed:

What was actually happening:

How I discovered it:

How I fixed it:

What I should remember next time:

## 5. Questions for future learning

- How does pgvector HNSW indexing work?
- How should hybrid search combine BM25/text and vector results?
- How can AST-based chunking preserve function relationships?
- How should ingestion handle concurrent webhook deliveries?

## 6. Next steps

- [ ] Complete ingestion reliability tests
- [ ] Validate chunking token limits
- [ ] Add embedding configuration metadata
- [ ] Benchmark retrieval quality