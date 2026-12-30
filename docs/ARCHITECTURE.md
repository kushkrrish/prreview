# Repository Architecture

This document describes the architecture that is implemented in this
repository today, why its main boundaries exist, and which parts are still
roadmap or scaffolding. It is intended as a shareable technical overview, not
as a claim that every planned production capability is already available.

## 1. Product and current scope

This project is a Python service that reviews GitHub pull requests for
security issues. A GitHub App webhook starts the review; a background worker
fetches the changed files, prepares review context, calls a structured-output
LLM reviewer, stores the result, and posts eligible findings as inline PR
comments.

The currently connected review path is **security-only**. The domain
contracts and category registries define security, quality, tests, and docs
agent types, but quality, tests, and docs reviewers are not currently invoked
by the worker. There is no frontend in the repository.

## 2. System context

```text
                         GitHub
                 pull_request webhook
                           |
                           v
             FastAPI service (backend/main.py)
             - HMAC-SHA256 validation
             - accepts supported PR actions
                           |
                           v
                      Redis queue
                     (ARQ job)
                           |
                           v
                ARQ worker (backend/worker.py)
                 /          |           \
                /           |            \
               v            v             v
       GitHub App API   PostgreSQL +   Embedding provider
       changed files    pgvector        Gemini / OpenAI
                            |
                            v
                    OpenRouter reviewer
                            |
             +--------------+---------------+
             |                              |
             v                              v
       Persist review data          GitHub inline comments
       (PR, findings, events)
```

Redis is used to hand work from the HTTP request to the worker; it is not the
system of record. PostgreSQL holds review records and code chunks. pgvector
stores vectors in the same database as the relational data.

## 3. Pull-request review flow

1. **Receive and authenticate.** `POST /webhooks/github` reads the raw request
   body and verifies `X-Hub-Signature-256` using the configured webhook secret
   and HMAC-SHA256. Invalid signatures receive HTTP 403.
2. **Filter and enqueue.** Only `pull_request` events with `opened`,
   `synchronize`, or `reopened` actions are queued. Required repository,
   installation, and pull-request identifiers are checked before the payload
   is submitted to the `process_pull_request` ARQ job in Redis. Other events
   are acknowledged as ignored.
3. **Fetch the patch.** The worker obtains a short-lived installation token
   using the GitHub App credentials and fetches each changed file's path,
   status, blob SHA, patch, additions, and deletions.
4. **Index changed content.** Files with patches are chunked and embedded.
   The `repo_name + file_path + file_sha + source` cache check avoids
   re-embedding an already indexed version. PR-diff chunks are marked
   `pr_diff`; files with no patch (for example binaries or oversized files)
   are skipped by this indexing step.
5. **Retrieve baseline context.** The review service splits patches into
   review-sized pieces, searches for similar chunks from the same repository
   whose source is `full_file`, and builds a bounded prompt. The baseline
   index is populated separately through the manual full-repository scan
   command; it is not automatically populated by the webhook flow.
6. **Review and validate.** The security agent sends the diff and labeled
   reference context to the configured OpenRouter model. It requests strict
   JSON output, validates it against the shared `Finding` contract, rejects
   findings outside added lines of the diff, and performs a second,
   findings-only cross-file risk pass when there are at least two findings.
7. **Persist.** The service creates or updates the PR row, replaces prior
   findings for that PR, and writes a `security_review_completed` event with
   finding count, retrieval references, skipped files, and cross-file review
   result.
8. **Publish.** The worker filters findings using the configured minimum
   confidence threshold and posts GitHub inline review comments on the
   reviewed commit. Already-existing matching comments are skipped, and an
   individual comment failure is logged without preventing other comments
   from being attempted.

### Diff and prompt safeguards

- `backend/agents/diff_utils.py` parses unified diff hunks and calculates new
  file line numbers locally. Removed lines have no new-side line number.
- The context builder omits deleted, binary/patchless, generated, vendored,
  lock, and build-output files and enforces character limits for diffs,
  references, and PR descriptions.
- Reference code is explicitly labeled as read-only, pre-PR background and
  must not itself generate findings. A per-review nonce marks prompt blocks.
- Retrieved chunks are filtered by source and similarity, deduplicated, and
  restricted to a per-repository search.
- The LLM can only return the structured fields in the `Finding` model.
  Findings must point to a changed file and anchor on an added line before
  they are eligible for publication.

## 4. Code organization

The repository is a **modular monolith**: one Python package contains the
HTTP entry point, worker, domain contracts, integrations, and data services.
The API and worker can run as separate processes, while sharing the same
modules and PostgreSQL database.

| Area | Responsibility and current state |
|---|---|
| `backend/main.py` | FastAPI app, lifecycle hook, root and health endpoints, and GitHub webhook verification/queueing. |
| `backend/worker.py` | ARQ job handler coordinating GitHub file retrieval, indexing, review, persistence, and comment publication. |
| `backend/agents/` | Diff parsing, prompt/context assembly, and the implemented OpenRouter security reviewer. |
| `backend/services/` | PR finding persistence and the changed-file ingestion, full-repository ingestion, chunking, embedding, and retrieval pipelines. |
| `backend/integrations/github_client.py` | GitHub App authentication, PR file retrieval, full default-branch file retrieval, and inline-comment publishing. |
| `backend/database/session.py` | SQLAlchemy async engine/session factory and FastAPI session dependency. |
| `backend/models/` | SQLAlchemy persistence models and enums. |
| `backend/core/` | Shared Pydantic finding/agent contracts and application exception types. |
| `backend/settings.py` | Environment-based configuration and validation. |
| `backend/scripts/` | Manual baseline repository scan and synthetic security-review evaluation. |
| `alembic/` | Versioned database schema migrations. |
| `tests/` | Unit and integration-oriented tests for review, retrieval, ingestion, chunking, and GitHub comment behavior. |
| `docs/adr/` | Architecture decision records; these capture intended decisions, not proof that each decision has a complete implementation. |

Several directories are currently organizational placeholders or extension
points rather than active runtime components: `backend/api/`,
`backend/job_queue/`, `backend/memory/`, `backend/observability/`,
`backend/orchestrator/`, `backend/prompts/`, `backend/reliability/`,
`backend/security/`, and `backend/webhook_receiver/`. Current webhook handling
is in `backend/main.py`, and the active job handler is in `backend/worker.py`.
There is no LangGraph workflow implementation in the current runtime.

## 5. Data and persistence

The current SQLAlchemy schema has four main tables:

| Table | Purpose |
|---|---|
| `prs` | A GitHub PR identifier, repository, title, author, status, and timestamps. |
| `findings` | Persisted security findings associated with a PR, including file, line, severity, category, and rendered comment text. |
| `code_chunks` | Repository-scoped text chunks, source (`pr_diff` or `full_file`), file SHA, chunk index, and optional 768-dimensional vector. |
| `agent_events` | JSON event payloads associated with a PR, including completion and retrieval-summary data. |

`code_chunks` has a uniqueness constraint over repository, path, source,
chunk index, and file SHA. Its HNSW index uses cosine distance. The source
column separates PR diffs from baseline file content so that retrieval can
return only baseline code instead of treating previous diffs as the current
repository state.

The migration history starts with the schema and then adds the `source`
column and its source-aware uniqueness constraint. `init.sql` enables
TimescaleDB, pgvector, and pg_trgm extensions in the local database container.
The currently described models/migrations do not implement every table or
capability mentioned in older design notes (for example, a separate HITL
review store or cost aggregates).

## 6. External systems and providers

- **GitHub App:** Authenticates installation API calls for fetching PR files,
  reading repository files for a baseline scan, and posting review comments.
  Webhook authenticity is checked independently using the shared webhook
  secret.
- **Redis + ARQ:** Provides asynchronous background job dispatch. The HTTP
  endpoint enqueues `process_pull_request`; `backend/worker.py` registers it.
- **PostgreSQL + pgvector:** Stores application records and code embeddings.
  `docker-compose.yml` provides a local TimescaleDB/PostgreSQL-compatible
  container and Redis; it does not define an application container.
- **Embeddings:** Gemini Embedding 2 is the primary implementation when the
  Google client is installed. OpenAI embeddings are configured as the
  fallback; vectors are configured for 768 dimensions to match the schema.
- **Security review LLM:** OpenRouter is used for structured security
  findings and the optional cross-file pass. The security reviewer does not
  fall back to another review provider/model.
- **Configuration:** `backend/settings.py` reads environment variables and an
  optional `.env` file. Credentials and connection strings should be supplied
  through the deployment environment, not committed to source control.

## 7. Design reasoning

### Modular monolith instead of microservices

The modules provide ownership boundaries without introducing internal
network calls or separate deployments. The API and worker are independently
runnable processes, but they share one codebase and data model. This keeps
early iteration and local operation manageable while leaving room to extract
parts later if scaling or team ownership requires it.

### Queue-bound webhook work

The webhook endpoint validates and enqueues rather than performing model and
repository work in the request. This limits webhook response time and moves
long-running work to an ARQ worker. Redis is therefore a transport/queue, not
durable review data.

### Postgres as the data spine

Relational PR state, audit-style events, and vectorized code chunks live
together in PostgreSQL. This avoids separate stores and keeps retrieval
scoped to the same repository and database. The local Compose image includes
TimescaleDB and pgvector extensions, while migrations remain the schema
source of truth.

### Separate PR-diff and baseline indexing

Changed diffs are useful both as review input and as efficient embedding
queries. Full-file baseline chunks provide surrounding code for retrieval.
The `source` discriminator, file-SHA cache, repository filter, similarity
ranking, and prompt budgets reduce redundant work and prevent unrelated
repository content from becoming review context.

### Deterministic boundaries around LLM output

The model proposes findings; application code handles line mapping, schema
validation, changed-line checks, confidence thresholds, persistence, and
GitHub comment placement. This keeps provider output from directly selecting
arbitrary paths or invalid line anchors. Reference code is distinguished
from the diff so that background context informs reasoning without being
treated as newly introduced code.

### Deliberate soft-failure behavior

Retrieval is best-effort: if it fails, a review can proceed with diff-only
context. The worker also logs indexing errors and continues to review. A
security-review exception is logged and currently produces no findings; one
failed GitHub comment does not stop the rest. These policies favor completing
useful partial work, but mean that operational monitoring and communicating
partial/failure status to users are important follow-up work.

## 8. Running and operating the current implementation

The README documents a local setup using Python, environment configuration,
Alembic migrations, and the application entry point. `docker-compose.yml`
starts only PostgreSQL/TimescaleDB and Redis; run the API and ARQ worker as
separate Python processes for the full webhook flow. A baseline can be
preloaded manually with `python -m backend.scripts.run_full_repo_scan
<installation_id> <owner/repo>`.

The HTTP surface currently includes:

- `POST /webhooks/github` — authenticated GitHub webhook receiver.
- `GET /` — basic process response.
- `GET /health` — basic process health response.

The API lifespan calls `init_database()` and `close_database()`, but those
functions in `backend/database/__init__.py` are currently lifecycle stubs.
The actual async engine/session factory is defined in
`backend/database/session.py`; schema setup is performed explicitly through
Alembic rather than by those stubs.

## 9. Implemented versus planned

**Implemented and connected:** webhook HMAC validation and queueing, ARQ
worker, GitHub App PR file retrieval, changed-file chunking/embedding,
optional manually populated full-repository baseline, repository-scoped
pgvector retrieval, one structured security reviewer, finding persistence,
completion event persistence, confidence-based inline comment publishing,
database migrations, and tests for selected components.

**Not currently connected or not complete:** quality/test/docs review agents,
parallel multi-agent orchestration, LangGraph workflow execution, automatic
baseline indexing on repository installation, a user-facing dashboard/API for
review records, a human-in-the-loop decision flow, a complete event/cost
observability pipeline, hard spend-budget enforcement, and production
reliability components such as a dedicated retry/circuit-breaker framework.
The `backend/database` lifecycle hooks are stubs, and Compose does not define
the application or worker services.

These are goals or extension points appearing in the README, build plan, ADRs,
contracts, and module layout; they should not be represented as already
available product behavior.

## 10. Key files

- `backend/main.py` — HTTP app and webhook-to-queue boundary.
- `backend/worker.py` — end-to-end background review job.
- `backend/agents/context_builder.py` — diff filtering, retrieval selection,
  and bounded prompt assembly.
- `backend/agents/diff_utils.py` — diff parsing and new-side line mapping.
- `backend/agents/security_agent.py` — structured security LLM call and
  validation.
- `backend/services/review_service.py` — retrieval/review coordination and
  persistence of findings/events.
- `backend/services/ingestion_service.py` — changed-file chunking, embedding,
  and cache-aware persistence.
- `backend/services/full_repo_ingestion.py` — baseline indexing.
- `backend/services/retrieval_service.py` — repository-scoped vector search.
- `backend/integrations/github_client.py` — GitHub App calls and comment
  publication.
- `backend/models/base.py` — relational and vector schema definitions.
- `backend/settings.py` — runtime configuration.
- `docker-compose.yml` — local database and Redis dependencies.
- `alembic/versions/` — database schema history.
- `docs/adr/` — recorded architectural decisions and rationale.
