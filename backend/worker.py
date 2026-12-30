"""ARQ background worker process."""

import asyncio
import logging

from arq.connections import RedisSettings

from backend.database.session import AsyncSessionLocal
from backend.integrations.github_client import get_pr_files
from backend.services.ingestion_service import ingest_changed_files
from backend.services.review_service import run_orchestrated_review
from backend.settings import settings

logging.basicConfig(level=settings.LOG_LEVEL)
logger = logging.getLogger(__name__)


async def process_pull_request(ctx: dict, payload: dict) -> None:
    """Background task: fetch PR diffs, ingest, run orchestrated review, and sync comments."""
    pr_number = payload.get("number")
    repo_full_name = payload.get("repository", {}).get("full_name")
    action = payload.get("action")
    installation_id = payload.get("installation", {}).get("id")

    logger.info("Worker picked up job: PR #%s (%s) in %s", pr_number, action, repo_full_name)

    if not repo_full_name or not installation_id or not pr_number:
        logger.error(
            "Incomplete pull request payload: number=%s repository=%s installation.id=%s",
            pr_number,
            repo_full_name,
            installation_id,
        )
        return

    changed_files = await asyncio.to_thread(
        get_pr_files, installation_id, repo_full_name, pr_number
    )

    for f in changed_files:
        logger.info(
            "  %s (%s) +%d/-%d",
            f.file_path, f.status, f.additions, f.deletions,
        )

    pull_request = payload.get("pull_request", {})
    head_sha = pull_request.get("head", {}).get("sha", "unknown")

    async with AsyncSessionLocal() as session:
        try:
            await ingest_changed_files(
                session,
                repo_full_name,
                pr_number,
                changed_files,
                installation_id=installation_id,
                head_sha=head_sha,
            )
        except Exception:  # noqa: BLE001 - review can proceed without retrieval context
            logger.exception(
                "Embedding/indexing failed for %s PR #%s; continuing with diff-only review",
                repo_full_name,
                pr_number,
            )
            await session.rollback()

        findings = await run_orchestrated_review(
            session,
            repo_name=repo_full_name,
            pr_number=pr_number,
            title=pull_request.get("title", "Untitled pull request"),
            description=pull_request.get("body"),
            head_sha=head_sha,
            author=pull_request.get("user", {}).get("login", "unknown"),
            changed_files=changed_files,
            installation_id=installation_id,
        )

    posted_count = sum(1 for f in findings if getattr(f, "github_comment_id", None) is not None)
    logger.info(
        "Review completed for %s PR #%s: %d open finding(s), %d with comment IDs",
        repo_full_name,
        pr_number,
        len(findings),
        posted_count,
    )


class WorkerSettings:
    """ARQ Worker configuration settings."""
    functions = [process_pull_request]
    redis_settings = RedisSettings.from_dsn(settings.REDIS_URL)
    job_timeout = 900