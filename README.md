# AI PR Review Agent

The AI PR Review Agent reviews GitHub pull requests by combining deterministic Python AST checks, hybrid code retrieval, and a LangGraph review workflow. It validates structured model output, merges overlapping findings, stores review state, and posts eligible findings as inline PR comments. The static checks do not call an LLM; the review agents do.

Reported evaluation headlines are **88% strict recall on the held-out set**, **84% on the development set**, and **90% fewer static-analysis flags in a 40-file audit**. The development table uses selected `exp4`/`exp5` snapshots; similarly named generic files record other runs. See [EVALUATION.md](EVALUATION.md) for the source mapping and data notes.

## How a review runs

1. GitHub sends a signed `pull_request` webhook to FastAPI at `/webhooks/github`. The handler processes `opened`, `synchronize`, and `reopened` actions. Other event types, including `push`, are ignored.
2. FastAPI verifies `X-Hub-Signature-256` with `GITHUB_WEBHOOK_SECRET` and queues the payload in Redis through ARQ.
3. The worker fetches changed files and patches from GitHub, parses diff line anchors, and ingests changed-file chunks.
4. The review service runs the deterministic AST rules `STAT001`–`STAT006` and gathers code context. When indexed context is available, retrieval first performs deterministic AST symbol/caller lookup, then combines pgvector and PostgreSQL full-text search with reciprocal rank fusion (RRF). Review retrieval is bounded to eight results per batch.
5. LangGraph runs the security and edge-case agents in parallel. The service then runs a separate cross-file security pass over merged findings. Model responses are validated against Pydantic schemas; untrusted PR content is wrapped in nonce-marked delimiters.
6. The service reconciles findings and posts eligible findings as inline review comments on changed lines. The review process does not edit PR files.

```mermaid
flowchart TD
    GH[GitHub pull_request webhook] --> API[FastAPI /webhooks/github]
    API --> HMAC{Verify HMAC signature}
    HMAC -->|valid, supported action| Q[Enqueue ARQ job in Redis]
    HMAC -->|invalid| Reject[Return 403]
    Q --> W[ARQ worker]
    W --> Fetch[Fetch PR files and patches]
    Fetch --> Ingest[Chunk and ingest changed files]
    Fetch --> Static[Run AST rules STAT001-STAT006]
    Ingest --> Context[Build diff and retrieved context]
    Static --> Context
    Context --> Graph[LangGraph: security + edge-case agents]
    Graph --> Merge[Merge and deduplicate findings]
    Merge --> Cross[Cross-file security pass]
    Cross --> Persist[Reconcile review state]
    Persist --> Comments[Post eligible inline PR comments]
```

## Repository layout

```text
backend/
  agents/             Review context, security/edge-case agents, graph, and finding merge
  core/               Shared finding contracts and workflow errors
  database/           SQLAlchemy engine and session helpers
  integrations/       GitHub App API client and webhook-related helpers
  models/             SQLAlchemy models and enums
  scripts/            Full-repository ingestion and a security evaluation command
  services/           Ingestion, chunking, embeddings, retrieval, and review orchestration
  main.py             FastAPI app and GitHub webhook endpoint
  settings.py         Runtime settings loaded from environment and .env
  worker.py           ARQ worker entry point and pull-request job
alembic/              Database migration environment and revisions
evals/
  cases/              Expected findings and retrieval labels
  results/            Evaluation JSON snapshots
  run_eval.py         Repeatable review evaluation runner
  run_retrieval_eval.py  Read-only indexed-context evaluation for one PR case
  eval_retrieval.py   Retrieval benchmark runner
  eval_summary.py     Markdown summary generator
scripts/diagnostics/  Database connection diagnostic
tests/                Unit and integration tests plus fixtures
docs/                 Architecture, build notes, and architecture decisions
docker-compose.yml    Local TimescaleDB and Redis services
init.sql              PostgreSQL extensions created on first DB startup
pyproject.toml        Package metadata, dependencies, and pytest configuration
requirements.txt      Editable install for tools expecting requirements.txt
```

## Requirements

- Python `>=3.10,<4.0` (the version range declared in `pyproject.toml`).
- PostgreSQL with the `timescaledb`, `vector`, and `pg_trgm` extensions, and Redis for webhook jobs.
- OpenRouter credentials for review agents and a Voyage API key for ingestion embeddings.
- A GitHub App with repository access for webhook processing, repository indexing, and the live-PR evaluation runner.
- For local webhook testing, expose the local server with a tunnel of your choice. The repository does not depend on a particular tunnel tool.

## GitHub App setup

1. Create a GitHub App and set its webhook URL to `https://<public-host>/webhooks/github`.
2. Set a webhook secret and copy the same value to `GITHUB_WEBHOOK_SECRET`.
3. Grant repository **Contents: read** and **Pull requests: read and write** permissions. GitHub provides repository metadata access automatically.
4. Subscribe to **Pull requests** events. The handler queues `opened`, `synchronize`, and `reopened` actions; it ignores `push` and other event types.
5. Generate and download an App private key. Keep the `.pem` file outside version control and set `GITHUB_PRIVATE_KEY_PATH` to its path.
6. Install the App on a test repository. Set `GITHUB_APP_ID` in `.env`; use the installation ID when running the full-repository scan or evaluations.

## Environment variables

Settings are loaded from `.env` with case-sensitive names. Required means required for the named operation; settings with defaults do not block process startup.

| Variable | Required | Purpose | Example |
|---|---|---|---|
| `DATABASE_URL` | Yes | Async PostgreSQL connection used by SQLAlchemy and Alembic. Use the asyncpg driver form. | `postgresql+asyncpg://prreview:local-password@localhost:5433/prreview` |
| `GEMINI_API_KEY` | Settings-required | Required by `Settings` validation, though current review and embedding code does not read it. | `not-used-by-current-code` |
| `OPENROUTER_API_KEY` | Review runtime | API key used by security, edge-case, and cross-file review calls. | `sk-or-...` |
| `OPENROUTER_REVIEW_MODEL` | No | OpenRouter model name. | `openai/gpt-oss-20b` |
| `OPENROUTER_TIMEOUT_SECONDS` | No | OpenRouter client timeout. | `60` |
| `OPENROUTER_MAX_INPUT_TOKENS` | No | Maximum estimated security-review input size. | `100000` |
| `VOYAGE_API_KEY` | Ingestion runtime | Required when creating embeddings for repository or changed-file chunks. | `pa-...` |
| `VOYAGE_EMBEDDING_MODEL` | No | Embedding model. | `voyage-code-4` |
| `EMBEDDING_DIMENSIONS` | No | Vector width; must match the database model and stored embeddings. | `1024` |
| `VOYAGE_RPM_LIMIT` | No | Voyage request-per-minute limit. | `3` |
| `VOYAGE_TPM_LIMIT` | No | Voyage token-per-minute limit. | `10000` |
| `VOYAGE_MAX_RETRIES` | No | Maximum embedding retry count. | `6` |
| `CHUNKER_VERSION` | No | Chunking cache version. | `ast-v1` |
| `EMBEDDING_CONFIG_VERSION` | No | Embedding cache version. | `dim-1024-v1` |
| `GITHUB_APP_ID` | GitHub operations | GitHub App numeric ID. | `123456` |
| `GITHUB_PRIVATE_KEY_PATH` | GitHub operations | Path to the App private-key PEM file. | `./github-key.pem` |
| `GITHUB_WEBHOOK_SECRET` | Webhook operations | HMAC secret shared with the GitHub App webhook configuration. | `replace-with-a-random-secret` |
| `EVAL_GITHUB_INSTALLATION_ID` | Evaluation runner | Installation ID used by `evals.run_eval`; `GITHUB_INSTALLATION_ID` is also accepted as an environment fallback. | `12345678` |
| `REDIS_URL` | Webhook queue | Redis connection for ARQ. | `redis://localhost:6379/0` |
| `ENVIRONMENT` | No | Environment label. | `development` |
| `LOG_LEVEL` | No | Python logging level. | `INFO` |
| `API_HOST` | No | FastAPI bind address. | `0.0.0.0` |
| `API_PORT` | No | FastAPI port. | `8000` |
| `MIN_CONFIDENCE_TO_POST` | No | Minimum finding confidence for inline comments. | `0.6` |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD` | Local Compose | Substitutions used by `docker-compose.yml`; they are not application settings. | `prreview`, `prreview`, `local-password` |

<details>
<summary>Legacy and ignored environment variables</summary>

These are retained for compatibility or appear in older configuration examples. They do not control the active OpenRouter review and Voyage embedding paths. The ignored names are not fields in `Settings` and are discarded by its `extra="ignore"` configuration.

| Variable | Status | Purpose / note |
|---|---|---|
| `GROQ_API_KEY`, `GROQ_REVIEW_MODEL`, `GROQ_MAX_INPUT_TOKENS` | Legacy Settings fields | Not used by the current review path. |
| `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL`, `OPENAI_EMBEDDING_DIMENSIONS` | Legacy Settings fields | Not used by the current embedding path; active dimensions come from `EMBEDDING_DIMENSIONS`. |
| `OPENAI_REVIEW_MODEL`, `GEMINI_REVIEW_MODEL`, `GEMINI_MAX_INPUT_TOKENS` | Ignored | Not declared in current `Settings`. |

</details>

## Run locally

### 1. Create the environment and install the package

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` and copy with `Copy-Item .env.example .env`.

Edit `.env` with the database URL, `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, and `VOYAGE_API_KEY`. Add the GitHub App values for webhook, indexing, and live evaluation use.

### 2. Start PostgreSQL and Redis

```bash
docker compose up -d database redis
```

Compose publishes PostgreSQL on port `5433` and Redis on `6379`. `init.sql` creates `timescaledb`, `vector`, and `pg_trgm` only when PostgreSQL first initializes an empty volume.

### 3. Apply migrations

```bash
python -m alembic upgrade head
```

### 4. Run the API and worker in separate terminals

```bash
python -m backend.main
```

```bash
arq backend.worker.WorkerSettings
```

The health endpoint is `http://localhost:8000/health`. The worker requires Redis and a configured database. Webhook processing also requires the GitHub App credentials.

### 5. Index a repository for retrieval

```bash
python -m backend.scripts.run_full_repo_scan <installation_id> <owner/repo>
```

This reads the repository’s default branch, chunks files, creates Voyage embeddings, and stores the `full_file` records used for cross-file retrieval. It requires a working database, GitHub App credentials, and `VOYAGE_API_KEY`.

Find `<installation_id>` in the `installation.id` field of a delivered GitHub App webhook payload (GitHub App settings > **Advanced** > recent deliveries). The command logs how many files were already cached and how many were newly indexed.

## Evaluation and tests

Run one case three times against the live GitHub PR and model provider, without writing review results to the application database:

```bash
python -m evals.run_eval evals/cases/pr18.expected.json 3 --retrieval-mode offline --save evals/results/holdout_pr18.json
```

Despite the runner option name `offline`, this still fetches the PR through GitHub and calls the configured model provider. `--retrieval-mode indexed` additionally reads indexed context from PostgreSQL; `both` compares the two modes.

Generate a Markdown summary from result JSON files with:

```bash
python -m evals.eval_summary evals/results/holdout_pr18.json evals/results/holdout_pr19.json evals/results/holdout_pr20.json evals/results/holdout_pr21.json --retrieval evals/results/retrieval_hybrid.json
```

The retrieval benchmark command accepts one or more labeled case files:

```bash
python -m evals.eval_retrieval evals/cases/pr15.expected.json evals/cases/pr16.expected.json evals/cases/pr17.expected.json --top-k 8 --mode hybrid --save evals/results/retrieval_hybrid.json
```

The current summary generator fills missing request/token/latency fields with zero. Treat those zero-like values as unavailable telemetry, not measured zero usage.

Run the checked-in tests with:

```bash
python -m pytest -q
```

There is no standalone static-rule audit CLI in the repository. Static analysis runs as part of the review pipeline and is covered by tests.

## Static analysis rules

The deterministic checks in `backend/services/static_analysis.py` use Python’s built-in AST module and currently run only on changed `.py` files; non-Python files are skipped. They produce evidence for the review; they are not a proof that a file is safe.

| Rule | Detects |
|---|---|
| `STAT001` | TLS certificate verification disabled, such as `verify=False`. |
| `STAT002` | External HTTP, LLM, or OCR calls without an explicit timeout. |
| `STAT003` | Potential sensitive data logged inside an exception handler. |
| `STAT004` | Possible empty-collection SQL `IN` construction without a guard. |
| `STAT005` | Route handlers without a visible authentication or authorization check. |
| `STAT006` | Untrusted data interpolated into an LLM prompt without a recognized wrapper. |

## Design Decisions & Challenges

- **AST-aware chunks:** Full-repository indexing keeps function, method, and class boundaries, carries import/class context, and expands PR hunks to enclosing syntax nodes; fixed line windows can split a symbol or lose its enclosing class/import context; AST caller/callee lookup separately preserves exact symbol relationships. Unknown file types still use a line-based fallback, and large nodes can be split by the chunker.
- **Code embeddings and cache identity:** The active service uses `voyage-code-4` at 1024 dimensions because repository code is the retrieval target; it has no OpenAI/Gemini embedding fallback, despite legacy `OPENAI_*` compatibility settings and a `GEMINI_API_KEY` setting. `CHUNKER_VERSION=ast-v1` and `EMBEDDING_CONFIG_VERSION=dim-1024-v1` are part of ingestion cache identity, so changing chunking or embedding configuration can invalidate reuse.
- **Voyage rate limits:** `VOYAGE_RPM_LIMIT=3`, `VOYAGE_TPM_LIMIT=10000`, and `VOYAGE_MAX_RETRIES=6` configure a sliding-window limiter and retry count. Uncached inputs are split into batches of at most 128 items and 85% of the token limit; network errors and HTTP 429/5xx responses get exponential backoff with jitter and `Retry-After` support. Pacing protects low-tier quotas, but a large scan can take time and still fails after retries are exhausted.
- **Hybrid retrieval:** Exact AST caller/callee lookup is combined with pgvector cosine search and PostgreSQL full-text search; Reciprocal Rank Fusion combines the semantic and lexical rankings. This helps exact symbol names that semantic similarity alone may rank poorly. Review retrieval returns at most 8 references per batch to bound prompt context; the separate retrieval benchmark reports Recall@8 and Precision@8.
- **Deterministic checks before model review:** ``STAT001-STAT006` run Python-AST checks on changed `.py` files before LLM reasoning, with no model tokens; the implementation describes under 10 ms per PR as its target, not a guaranteed timing. The rules provide direct evidence for common patterns, while their syntax and Python-only scope mean they cannot establish that code is safe.
- **Tuning and operational trade-offs:** The reported 40-file audit went from 20 total flags to 2 after tuning, including `STAT003` dropping from 17 to 0; the raw audit output is not checked in. The security agent validates model schemas and retries once for a top-level schema failure, otherwise raising `SecurityReviewFailedError`; duplicate findings still hurt measured precision, and saved runs identify graph/model work as the main latency component (`graph_ms` is logged per batch).

## Security and current limits

- Webhooks use HMAC-SHA256 verification and constant-time signature comparison.
- PR metadata, diffs, and retrieved references are wrapped as untrusted content with nonce-marked delimiters.
- Model outputs use strict JSON-schema requests and Pydantic validation. The security agent retries once after a top-level schema failure; the edge-case agent currently does not share that retry path.
- The review graph analyzes and comments on changes; it does not modify source files. Only configured review comments are written back to GitHub.
- Evaluation cases are a small hand-labeled set. Model latency dominates runtime, and results can vary across repeated calls.
- The evaluation files contain multiple snapshots from different runs; [EVALUATION.md](EVALUATION.md) identifies which ones support the reported development table.
