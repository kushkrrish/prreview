"""Connect retrieval, orchestrated specialist LLM review, and durable PR findings.

Run flow (no DB transaction is ever held across LLM or GitHub calls):

  1. CLAIM      short tx : lock PR, idempotency check, atomically claim the run.
  2. REVIEW     no tx    : batched retrieval + LangGraph + cross-file review (slow).
  3. RECONCILE  short tx : lock PR, verify claim, upsert findings, update missed_runs.
  4. POST       tiny txs : claim pending_post rows, ONE shared GitHub context, validate
                           lines locally, post + save comment id per row (committed
                           immediately), PATCH changed comments.
  5. EVENT      short tx : record AgentEvent.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence

from sqlalchemy import and_, case, func, or_, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from backend.services.static_analysis import (
    StaticFinding,
    format_static_findings_block,
    merge_static_findings_floor,
    run_static_analysis_batch,
)
from sqlalchemy.ext.asyncio import AsyncSession

from backend.agents.context_builder import (
    PatchFile,
    RetrievedChunk,
    build_review_context,
    split_diff_by_file,
)

from backend.agents.review_graph import DEFAULT_CONTEXT_LIMITS, REVIEW_GRAPH, _SEVERITY_RANK
from backend.agents.security_agent import review_cross_file_findings
from backend.integrations.github_client import (
    create_inline_review_comment,
    create_posting_context,
    list_review_comments,
    update_inline_review_comment,
)
from backend.models import AgentEvent, Finding as FindingRecord, PR
from backend.services.retrieval_service import RetrievalConfig, retrieve_context


logger = logging.getLogger(__name__)

MISSED_RUNS_THRESHOLD = 2
CLAIM_TTL = timedelta(minutes=10)    # a crashed run's claim expires after this
POSTING_TTL = timedelta(minutes=5)   # a crashed 'posting' row is retried after this
_MARKER_RE = re.compile(r"<!-- fp:(\S+) -->")
POST_INTERVAL_S = 1.0  # pace GitHub write requests (secondary rate limits)
BATCH_DIFF_CHARS = 12_000  # ~6k tokens of diff; lower to 12_000 if 20B recall drops


# --------------------------------------------------------------------------- helpers
def _severity_str(severity: Any) -> str:
    return str(severity.value if hasattr(severity, "value") else severity).lower()


def _format_comment(finding: Any) -> str:
    return f"{finding.summary}\n\n{finding.rationale}\n\nSuggestion: {finding.suggestion}"


def _with_marker(body: str, fingerprint: str) -> str:
    """Hidden marker lets us find our own comment on GitHub after a crash."""
    return f"{body}\n\n<!-- fp:{fingerprint} -->"


def _pair_sort_key(pf: PatchFile) -> tuple[str, int, str]:
    """Keep implementation files and their matching test files adjacent in batch order."""
    p = Path(pf.path)
    stem = p.stem
    is_test = 1 if (stem.startswith("test_") or stem.endswith("_test")) else 0
    base = stem.removeprefix("test_").removesuffix("_test")
    return (base, is_test, pf.path)


def _make_batches(
    patch_files: Sequence[PatchFile],
    *,
    max_batch_chars: int = BATCH_DIFF_CHARS,
    max_single_file_chars: int = 5_000,
) -> list[list[PatchFile]]:
    """Group PR chunks into size-bounded batches with at most one chunk per file_path."""
    # min_chars=0 ensures small 1-line security changes (e.g. verify=False) are never dropped.
    chunks = split_diff_by_file(
        patch_files,
        min_chars=0,
        max_chars=max_single_file_chars,
    )
    chunks.sort(key=_pair_sort_key)

    batches: list[list[PatchFile]] = []
    current: list[PatchFile] = []
    current_paths: set[str] = set()
    current_chars = 0

    for chunk in chunks:
        chunk_len = len(chunk.patch or "")
        # Never put two chunks of the same file in one batch (valid_right_lines overwrites).
        same_file_in_batch = chunk.path in current_paths
        exceeds_budget = current and (current_chars + chunk_len > max_batch_chars)

        if same_file_in_batch or exceeds_budget:
            batches.append(current)
            current = []
            current_paths = set()
            current_chars = 0

        current.append(chunk)
        current_paths.add(chunk.path)
        current_chars += chunk_len

    if current:
        batches.append(current)

    return batches


async def _lock_pr(session: AsyncSession, pr_id: Any) -> None:
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtext(:lock_key))"),
        {"lock_key": str(pr_id)},
    )


async def _load_open(session: AsyncSession, pr_id: Any) -> list[FindingRecord]:
    """Fresh read of open findings (safe to call after a commit expired old objects)."""
    result = await session.execute(
        select(FindingRecord)
        .where(FindingRecord.pr_id == pr_id, FindingRecord.status == "open")
        .execution_options(populate_existing=True)
    )
    return list(result.scalars().all())


async def _get_or_create_pr(
    session: AsyncSession, repo_name: str, pr_number: int, title: str, author: str
) -> PR:
    stmt = select(PR).where(PR.github_pr_id == pr_number, PR.repo_name == repo_name)
    pr = (await session.execute(stmt)).scalar_one_or_none()
    if pr is None:
        try:
            async with session.begin_nested():
                pr = PR(
                    github_pr_id=pr_number,
                    repo_name=repo_name,
                    title=title,
                    author=author,
                    status="analyzing",
                )
                session.add(pr)
        except IntegrityError:  # another worker created it first
            pr = (await session.execute(stmt)).scalar_one()
    else:
        pr.title, pr.author = title, author
    return pr


async def _release_claim(session: AsyncSession, pr_id: Any, head_sha: str) -> None:
    """Free our claim after a failure so a retry is not blocked for CLAIM_TTL."""
    try:
        await session.execute(
            update(PR)
            .where(PR.id == pr_id, PR.review_head_sha == head_sha)
            .values(review_started_at=None)
        )
        await session.commit()
    except Exception:  # noqa: BLE001 - never mask the original error
        logger.exception("Failed to release review claim for PR %s", pr_id)
        await session.rollback()

# --------------------------------------------------------------------------- step 2
async def _review_chunks(
    session: AsyncSession | None,
    *,
    repo_name: str,
    pr_number: int,
    title: str,
    description: str | None,
    head_sha: str,
    changed_files: list,
    offline: bool = False,
    read_only_retrieval: bool = False,
) -> dict[str, Any]:
    """Slow part: batched retrieval + LangGraph, merged by code-anchored fingerprint.

    ``offline`` is for the evaluation harness. It skips all database-backed
    retrieval (including the graph's lazy Stage 3 lookup). ``read_only_retrieval``
    enables only initial Stage 1/2 retrieval inside a read-only transaction; Stage 3
    remains disabled when ``offline`` is true.
    """
    patch_files = [
        PatchFile(f.file_path, f.patch, f.status, content=f.content)
        for f in changed_files
    ]
    changed_by_path = {f.file_path: f for f in changed_files}
    pr_file_keys = [f"{f.file_path}@{f.file_sha}" for f in changed_files]
    batches = _make_batches(patch_files, max_batch_chars=BATCH_DIFF_CHARS)

    skipped_paths: list[str] = []
    reference_paths: list[str] = []
    failed_agents: list[str] = []
    reviewed_files: set[str] = set()
    total_stage3_calls = 0
    merged_by_fp: dict[str, tuple[Any, dict[str, Any]]] = {}
    all_static_hits: list[StaticFinding] = []
    timings_ms = {
        "retrieval": 0,
        "context": 0,
        "static_analysis": 0,
        "graph": 0,
        "cross_file": 0,
    }
    retrieval_candidates = 0
    retrieval_candidate_paths: set[str] = set()
    selected_reference_chunks = 0
    selected_reference_paths: set[str] = set()
    review_started = time.perf_counter()

    for batch in batches:
        batch_paths = [pf.path for pf in batch]
        batch_path_set = set(batch_paths)

        # Stage 1 & 2 retrieval: reuse stored pr_diff embeddings (0 extra Voyage API calls)
        t_ret = time.perf_counter()
        batch_changed_files = [
            changed_by_path[pf.path]
            for pf in batch
            if pf.path in changed_by_path
        ]
        if not offline or read_only_retrieval:
            assert session is not None
            if read_only_retrieval:
                await session.execute(text("SET TRANSACTION READ ONLY"))
            retrieved = await retrieve_context(
                session,
                repo_name=repo_name,
                changed_files=batch_changed_files,
                config=RetrievalConfig(
                    neighbors_per_query=4,
                    max_results=8,
                    exclude_pr_files=True,
                ),
            )
        else:
            retrieved = []
        # Never include reference chunks for files already in this batch's PR DIFF.
        retrieved = [r for r in retrieved if r.file_path not in batch_path_set]
        retrieval_candidates += len(retrieved)
        retrieval_candidate_paths.update(r.file_path for r in retrieved)
        # Retrieval is read-only: commit so the connection goes back to the pool
        # before the slow LLM calls start.
        if not offline or read_only_retrieval:
            assert session is not None
            await session.commit()
        retrieval_ms = int((time.perf_counter() - t_ret) * 1000)
        timings_ms["retrieval"] += retrieval_ms

        t_context = time.perf_counter()
        context = build_review_context(
            repo=repo_name,
            pr_number=pr_number,
            head_sha=head_sha,
            title=title,
            description=description,
            files=batch,
            retrieved=retrieved,
            limits=DEFAULT_CONTEXT_LIMITS,
        )
        context_ms = int((time.perf_counter() - t_context) * 1000)
        timings_ms["context"] += context_ms
        selected_reference_chunks += len(context.reference_paths)
        selected_reference_paths.update(context.reference_paths)

        t_static = time.perf_counter()
        static_by_file = run_static_analysis_batch(
            [(pf.path, pf.content) for pf in batch],
            valid_right_lines=context.valid_right_lines,
        )
        static_ms = int((time.perf_counter() - t_static) * 1000)
        timings_ms["static_analysis"] += static_ms
        static_hits = [h for hits in static_by_file.values() for h in hits]
        all_static_hits.extend(static_hits)
        if static_hits:
            logger.info("STATIC_ANALYSIS pr=%d hits=%d rules=%s", pr_number, len(static_hits), [h.rule_id for h in static_hits])
            context.shared_prompt = f"{context.shared_prompt}\n\n{format_static_findings_block(static_hits)}"

        # Only count files actually sent to the model (keeps missed_runs accurate).
        reviewed_files.update(f.path for f in context.files)
        skipped_paths.extend(item.path for item in context.skipped)

        if not context.files:
            continue

        t_graph = time.perf_counter()
        graph_output = await REVIEW_GRAPH.ainvoke(
            {
                "repo_name": repo_name,
                "pr_number": pr_number,
                "head_sha": head_sha,
                "title": title,
                "description": description,
                "patch_files": batch,
                "pr_file_keys": pr_file_keys,
                "stage1_2_chunks": retrieved,
                "ast_chunks_by_file": None,
                "context": context,
                "stage3_chunks": [],
                "stage3_calls_used": 0,
                "stage3_round": 0,
                "requested_symbols": [],
                "requested_queries": [],
                "agents_needing_retry": [],
                "agent_findings": [],
                "failed_agents": [],
                "merged_findings": [],
                "merged_fingerprints": [],
                "finding_identities": {},
                "offline": offline or read_only_retrieval,
            }
        )
        graph_ms = int((time.perf_counter() - t_graph) * 1000)
        timings_ms["graph"] += graph_ms

        chunk_identities = graph_output.get("finding_identities", {})
        final_ctx = graph_output.get("context", context)
        chunk_merged = graph_output.get("merged_findings", [])

        logger.info(
            "CHUNK_DONE repo=%s pr=%d files=%s retrieval_ms=%d graph_ms=%d "
            "refs=%d findings=%d stage3_calls=%d failed_agents=%s",
            repo_name,
            pr_number,
            ",".join(batch_paths),
            retrieval_ms,
            graph_ms,
            len(final_ctx.reference_paths),
            len(chunk_merged),
            graph_output.get("stage3_calls_used", 0),
            graph_output.get("failed_agents", []),
        )

        for finding, fp in zip(
            chunk_merged,
            graph_output.get("merged_fingerprints", []),
        ):
            meta = chunk_identities[fp]

            if fp not in merged_by_fp:
                merged_by_fp[fp] = (finding, meta)
            else:
                existing_finding, existing_meta = merged_by_fp[fp]
                existing_meta["merged_from"].extend(meta.get("merged_from", []))
                if _SEVERITY_RANK.get(_severity_str(finding.severity), 0) > _SEVERITY_RANK.get(
                    _severity_str(existing_finding.severity), 0
                ):
                    merged_by_fp[fp] = (finding, existing_meta)

        failed_agents.extend(graph_output.get("failed_agents", []))
        total_stage3_calls += graph_output.get("stage3_calls_used", 0)
        reference_paths.extend(final_ctx.reference_paths)

    t_cross = time.perf_counter()
    cross_file_review = await review_cross_file_findings([item[0] for item in merged_by_fp.values()])
    cross_file_ms = int((time.perf_counter() - t_cross) * 1000)
    timings_ms["cross_file"] = cross_file_ms
    promoted_static = merge_static_findings_floor(merged_by_fp, all_static_hits)
    if promoted_static:
        logger.info(
            "STATIC_ANALYSIS_FLOOR pr=%d promoted=%d",
            pr_number,
            promoted_static,
        )
    timings_ms["total"] = int((time.perf_counter() - review_started) * 1000)

    return {
        "merged_by_fp": merged_by_fp,
        "reviewed_files": reviewed_files,
        "failed_agents": failed_agents,
        "skipped_paths": skipped_paths,
        "reference_paths": reference_paths,
        "stage3_calls": total_stage3_calls,
        "cross_file_review": cross_file_review,
        "cross_file_ms": cross_file_ms,
        "timings_ms": timings_ms,
        "retrieval_candidates": retrieval_candidates,
        "retrieval_candidate_paths": sorted(retrieval_candidate_paths),
        "selected_reference_chunks": selected_reference_chunks,
        "selected_reference_paths": sorted(selected_reference_paths),
    }


# --------------------------------------------------------------------------- step 3
async def _reconcile(
    session: AsyncSession,
    *,
    pr_id: Any,
    head_sha: str,
    merged_by_fp: dict[str, tuple[Any, dict[str, Any]]],
    reviewed_files: set[str],
    degraded: bool = False,
) -> dict[str, Any] | None:
    """Short tx: upsert findings. Returns None if a newer commit superseded this run.

    degraded=True means an agent failed: absence of a finding then proves nothing, so
    missed_runs is not incremented and the commit is not marked as fully reviewed.
    """
    await _lock_pr(session, pr_id)

    pr = (
        await session.execute(
            select(PR)
            .where(PR.id == pr_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    ).scalar_one()
    if pr.review_head_sha != head_sha:
        logger.info("Review for sha=%s superseded by sha=%s; discarding", head_sha, pr.review_head_sha)
        await session.rollback()
        return None

    existing_rows = (
        await session.execute(
            select(FindingRecord)
            .where(FindingRecord.pr_id == pr_id)
            .execution_options(populate_existing=True)
        )
    ).scalars().all()
    existing_by_fp = {row.fingerprint: row for row in existing_rows if row.fingerprint}

    seen_fps: set[str] = set()
    patch_jobs: list[tuple[str, int, str]] = []  # (fingerprint, github_comment_id, body)
    skipped_dismissed = 0

    for fp, (finding, meta) in merged_by_fp.items():
        seen_fps.add(fp)
        severity = _severity_str(finding.severity)
        category = meta.get("category_family") or getattr(finding, "category", None) or str(finding.agent_type)
        comment_body = _format_comment(finding)
        existing = existing_by_fp.get(fp)

        if existing and existing.status == "dismissed":
            skipped_dismissed += 1
            continue

        if existing and existing.status == "posting":
            next_status = "posting"  # another run is mid-post; do not disturb it
        elif (existing and existing.github_comment_id) or finding.line_start is None:
            next_status = "open"     # already on GitHub, or no line to anchor an inline comment
        else:
            next_status = "pending_post"

        if existing and existing.github_comment_id and existing.comment != comment_body:
            patch_jobs.append((fp, existing.github_comment_id, comment_body))

        stmt = (
            pg_insert(FindingRecord)
            .values(
                pr_id=pr_id,
                file_path=finding.file_path,
                line_number=finding.line_start,
                severity=severity,
                category=category,
                comment=comment_body,
                fingerprint=fp,
                anchor_hash=meta.get("anchor_hash"),
                enclosing_symbol=meta.get("enclosing_symbol"),
                status=next_status,
                missed_runs=0,
                first_seen_sha=(
                    existing.first_seen_sha if existing and existing.first_seen_sha else head_sha
                ),
                last_seen_sha=head_sha,
                github_comment_id=existing.github_comment_id if existing else None,
                merged_from=meta.get("merged_from"),
                updated_at=func.now(),
            )
            .on_conflict_do_update(
                constraint="uq_findings_pr_fingerprint",
                set_={
                    "line_number": finding.line_start,
                    "severity": severity,
                    "category": category,
                    "comment": comment_body,
                    "anchor_hash": meta.get("anchor_hash"),
                    "enclosing_symbol": meta.get("enclosing_symbol"),
                    # Decided in SQL, not from the Python copy read earlier: a poster may
                    # have claimed this row since then, and must keep both its status
                    # and its TTL clock.
                    "status": case(
                        (FindingRecord.status == "posting", "posting"),
                        else_=next_status,
                    ),
                    "missed_runs": 0,
                    "last_seen_sha": head_sha,
                    "merged_from": meta.get("merged_from"),
                    "updated_at": case(
                        (FindingRecord.status == "posting", FindingRecord.updated_at),
                        else_=func.now(),
                    ),
                },
                where=FindingRecord.status != "dismissed",
            )
        )
        await session.execute(stmt)

    # missed_runs: only open findings in files actually reviewed this run
    missed_incremented = 0
    resolved_count = 0
    for fp, row in existing_by_fp.items():
        if degraded or fp in seen_fps or row.status != "open" or row.file_path not in reviewed_files:
            continue
        row.missed_runs = (row.missed_runs or 0) + 1
        missed_incremented += 1
        if row.missed_runs >= MISSED_RUNS_THRESHOLD:
            row.status = "resolved"
            resolved_count += 1

    if not degraded:  # a degraded run is retried on the next trigger for this sha
        pr.last_reviewed_sha = head_sha
    pr.review_started_at = None
    pr.status = "analyzed"
    await session.commit()

    return {
        "patch_jobs": patch_jobs,
        "skipped_dismissed": skipped_dismissed,
        "missed_incremented": missed_incremented,
        "resolved_count": resolved_count,
    }


# --------------------------------------------------------------------------- step 4
def _marker_map(comments: list[dict]) -> dict[str, int]:
    """fingerprint -> github comment id for comments we already posted (crash recovery)."""
    found: dict[str, int] = {}
    for c in comments:
        m = _MARKER_RE.search(c.get("body") or "")
        if m:
            found[m.group(1)] = c["id"]
    return found


async def _release_rows(session: AsyncSession, row_ids: list[Any], status: str = "pending_post") -> None:
    """Move rows we claimed ('posting') to another status; never touches rows another run owns."""
    if not row_ids:
        return
    await session.execute(
        update(FindingRecord)
        .where(FindingRecord.id.in_(row_ids), FindingRecord.status == "posting")
        .values(status=status, updated_at=func.now())
    )
    await session.commit()


async def _sync_github(
    session: AsyncSession,
    *,
    pr_id: Any,
    installation_id: int,
    repo_name: str,
    pr_number: int,
    head_sha: str,
    changed_files: list,
    patch_jobs: list[tuple[str, int, str]],
) -> dict[str, int]:
    """Post new comments and PATCH changed ones using ONE shared GitHub context."""
    stats = {"posted": 0, "patched": 0, "post_failed": 0}

    # Atomically claim rows so two runs can never post the same finding.
    claimed = (
        await session.execute(
            update(FindingRecord)
            .where(
                FindingRecord.pr_id == pr_id,
                FindingRecord.github_comment_id.is_(None),
                FindingRecord.line_number.is_not(None),
                or_(
                    FindingRecord.status == "pending_post",
                    and_(
                        FindingRecord.status == "posting",
                        FindingRecord.updated_at < func.now() - POSTING_TTL,
                    ),
                ),
            )
            .values(status="posting", updated_at=func.now())
            .returning(
                FindingRecord.id,
                FindingRecord.file_path,
                FindingRecord.line_number,
                FindingRecord.comment,
                FindingRecord.fingerprint,
            )
        )
    ).all()
    await session.commit()
    if not claimed and not patch_jobs:
        return stats

    claimed_ids = [r.id for r in claimed]
    try:  # ~3 HTTP calls for the whole run (client, repo, pull, commit) instead of ~5 per comment
        ctx = await asyncio.to_thread(
            create_posting_context,
            installation_id=installation_id,
            repo_full_name=repo_name,
            pr_number=pr_number,
            head_sha=head_sha,
            changed_files=changed_files,
        )
    except Exception:  # noqa: BLE001
        logger.exception("Could not open GitHub context for %s PR #%d", repo_name, pr_number)
        await _release_rows(session, claimed_ids)  # retry on the next run
        return stats

    known: dict[str, int] = {}
    if claimed:
        try:
            known = _marker_map(
                await asyncio.to_thread(
                    list_review_comments,
                    installation_id=installation_id,
                    repo_full_name=repo_name,
                    pr_number=pr_number,
                    posting_ctx=ctx,
                )
            )
        except Exception:  # noqa: BLE001
            logger.exception("Could not list existing review comments for %s PR #%d", repo_name, pr_number)

    wrote = False

    async def pace() -> None:
        nonlocal wrote
        if wrote:
            await asyncio.sleep(POST_INTERVAL_S)
        wrote = True

    for row in claimed:
        comment_id = known.get(row.fingerprint)  # already on GitHub (crashed run)
        if comment_id is None:
            allowed = ctx.valid_right_lines.get(row.file_path)
            if not allowed or row.line_number not in allowed:
                # Deterministic failure: the line is not in the PR diff. Do not retry every run.
                logger.warning("Line %s:%s is outside the PR diff; marking post_failed", row.file_path, row.line_number)
                await _release_rows(session, [row.id], status="post_failed")
                stats["post_failed"] += 1
                continue
            await pace()
            try:
                comment_id = await asyncio.to_thread(
                    create_inline_review_comment,
                    installation_id=installation_id,
                    repo_full_name=repo_name,
                    pr_number=pr_number,
                    head_sha=head_sha,
                    file_path=row.file_path,
                    line=row.line_number,
                    body=_with_marker(row.comment, row.fingerprint),
                    posting_ctx=ctx,
                )
            except Exception:  # noqa: BLE001 - one failed line must not abort others
                logger.exception("Failed to post comment for %s PR #%d at %s:%s",
                                 repo_name, pr_number, row.file_path, row.line_number)
                comment_id = None

        if comment_id is None:  # transient failure: retry on the next run
            await _release_rows(session, [row.id])
            continue

        # Commit immediately: a later crash must never lose this comment id.
        await session.execute(
            update(FindingRecord)
            .where(FindingRecord.id == row.id)
            .values(github_comment_id=comment_id, status="open", updated_at=func.now())
        )
        await session.commit()
        stats["posted"] += 1

    for fp, comment_id, body in patch_jobs:
        await pace()
        try:
            await asyncio.to_thread(
                update_inline_review_comment,
                installation_id=installation_id,
                repo_full_name=repo_name,
                pr_number=pr_number,
                comment_id=comment_id,
                body=_with_marker(body, fp),
                posting_ctx=ctx,
            )
            stats["patched"] += 1
        except Exception:  # noqa: BLE001
            logger.exception("Failed to PATCH comment %s for %s PR #%d", comment_id, repo_name, pr_number)

    return stats


# --------------------------------------------------------------------------- entry
async def run_orchestrated_review(
    session: AsyncSession,
    *,
    repo_name: str,
    pr_number: int,
    title: str,
    description: str | None,
    head_sha: str,
    author: str,
    changed_files: list,
    installation_id: int | None = None,
) -> list[FindingRecord]:
    """Review one PR via LangGraph, reconcile findings in Postgres, and sync GitHub comments."""
    t_start = time.perf_counter()
    timings: dict[str, int] = {}

    # ---- STEP 1: claim (short transaction) ------------------------------------
    pr = await _get_or_create_pr(session, repo_name, pr_number, title, author)
    await session.flush()
    pr_id = pr.id
    await _lock_pr(session, pr_id)

    pending_rows = (
        await session.execute(
            select(FindingRecord.id).where(
                FindingRecord.pr_id == pr_id,
                FindingRecord.status.in_(("pending_post", "posting")),
            )
        )
    ).all()
    resume_only = False

    if pr.last_reviewed_sha == head_sha:
        if not pending_rows:
            logger.info("Skipping duplicate review for %s PR #%s at sha=%s", repo_name, pr_number, head_sha)
            await session.commit()
            return await _load_open(session, pr_id)
        resume_only = True  # same commit, but a crashed run left comments unposted
    else:
        claimed = (
            await session.execute(
                update(PR)
                .where(
                    PR.id == pr_id,
                    or_(
                        PR.review_started_at.is_(None),
                        PR.review_started_at < func.now() - CLAIM_TTL,
                        PR.review_head_sha.is_distinct_from(head_sha),
                    ),
                )
                .values(review_started_at=func.now(), review_head_sha=head_sha, status="analyzing")
                .returning(PR.id)
            )
        ).first()
        if claimed is None:
            logger.info("Review already running for %s PR #%s; exiting", repo_name, pr_number)
            await session.commit()
            return await _load_open(session, pr_id)
    await session.commit()
    t_claim = time.perf_counter()
    timings["claim_ms"] = int((t_claim - t_start) * 1000)

    # ---- STEPS 2 + 3: review (no tx) → reconcile (short tx) -------------------
    stats: dict[str, Any] = {}
    outcome: dict[str, Any] = {
        "patch_jobs": [],
        "skipped_dismissed": 0,
        "missed_incremented": 0,
        "resolved_count": 0,
    }
    finding_count = 0
    t_rec_end = t_claim

    if not resume_only:
        try:
            t_rev_start = time.perf_counter()
            stats = await _review_chunks(
                session,
                repo_name=repo_name,
                pr_number=pr_number,
                title=title,
                description=description,
                head_sha=head_sha,
                changed_files=changed_files,
            )
            t_rev_end = time.perf_counter()
            timings["review_ms"] = int((t_rev_end - t_rev_start) * 1000)
            timings["cross_file_ms"] = stats.get("cross_file_ms", 0)

            reconciled = await _reconcile(
                session,
                pr_id=pr_id,
                head_sha=head_sha,
                merged_by_fp=stats["merged_by_fp"],
                reviewed_files=stats["reviewed_files"],
                degraded=bool(stats["failed_agents"]),
            )
            t_rec_end = time.perf_counter()
            timings["reconcile_ms"] = int((t_rec_end - t_rev_end) * 1000)
        except Exception:
            await session.rollback()
            await _release_claim(session, pr_id, head_sha)
            raise

        if reconciled is None:  # a newer commit took over; leave GitHub to that run
            return await _load_open(session, pr_id)
        outcome = reconciled
        finding_count = len(stats["merged_by_fp"])

    # ---- STEP 4: GitHub sync (no tx; one tiny commit per comment) -------------
    sync = {"posted": 0, "patched": 0, "post_failed": 0}
    if installation_id is not None:
        sync = await _sync_github(
            session,
            pr_id=pr_id,
            installation_id=installation_id,
            repo_name=repo_name,
            pr_number=pr_number,
            head_sha=head_sha,
            changed_files=changed_files,
            patch_jobs=outcome["patch_jobs"],
        )
    t_sync_end = time.perf_counter()
    timings["github_sync_ms"] = int((t_sync_end - t_rec_end) * 1000)
    timings["total_ms"] = int((t_sync_end - t_start) * 1000)

    logger.info(
        "REVIEW_SUMMARY repo=%s pr=%d sha=%s mode=%s degraded=%s "
        "findings=%d posted=%d patched=%d post_failed=%d "
        "failed_agents=%s stage3_calls=%d refs=%d skipped=%d "
        "claim_ms=%d review_ms=%d cross_file_ms=%d reconcile_ms=%d "
        "github_sync_ms=%d total_ms=%d",
        repo_name,
        pr_number,
        head_sha[:8],
        "resume" if resume_only else "full",
        bool(stats.get("failed_agents")),
        finding_count,
        sync["posted"],
        sync["patched"],
        sync["post_failed"],
        sorted(set(stats.get("failed_agents", []))),
        stats.get("stage3_calls", 0),
        len(set(stats.get("reference_paths", []))),
        len(set(stats.get("skipped_paths", []))),
        timings.get("claim_ms", 0),
        timings.get("review_ms", 0),
        timings.get("cross_file_ms", 0),
        timings.get("reconcile_ms", 0),
        timings.get("github_sync_ms", 0),
        timings.get("total_ms", 0),
    )

    # ---- STEP 5: audit event --------------------------------------------------
    cross = stats.get("cross_file_review")
    session.add(
        AgentEvent(
            pr_id=pr_id,
            event_type="orchestrated_review_completed" if not resume_only else "review_post_resumed",
            payload={
                "finding_count": finding_count,
                "posted_count": sync["posted"],
                "patched_count": sync["patched"],
                "post_failed_count": sync["post_failed"],
                "skipped_dismissed": outcome["skipped_dismissed"],
                "missed_incremented": outcome["missed_incremented"],
                "resolved_count": outcome["resolved_count"],
                "failed_agents": sorted(set(stats.get("failed_agents", []))),
                "stage3_calls_used": stats.get("stage3_calls", 0),
                "reference_paths": sorted(set(stats.get("reference_paths", []))),
                "skipped_files": sorted(set(stats.get("skipped_paths", []))),
                "cross_file_risk": getattr(cross, "cross_file_risk", None),
                "cross_file_rationale": getattr(cross, "rationale", None),
                "timings_ms": timings,
            },
        )
    )
    await session.commit()
    return await _load_open(session, pr_id)


# Keep alias so worker.py keeps working without import breaks
run_security_review = run_orchestrated_review
