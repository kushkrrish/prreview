"""LangGraph orchestrator for parallel specialist PR review with lazy Stage 3 retrieval.

Flow:
  START -> prepare_review -> [security_agent, edge_case_agent] (fan-out)
        -> merge_findings (fan-in, overlap + family deduplication)
        -> (if stage3_round == 0 and any agent requested missing context)
             stage3_retrieval (short-lived AsyncSessionLocal)
             -> rebuild_context
             -> re-run only agents_needing_retry
             -> merge_findings
        -> END
"""
from __future__ import annotations

import logging
import re
from typing import Annotated, Mapping, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph

from backend.agents.context_builder import (
    ContextLimits,
    PatchFile,
    ReviewContext,
    RetrievedChunk,
    build_review_context,
)
from backend.agents.edge_case_agent import review_edge_cases
from backend.agents.finding_merge import merge_findings
from backend.agents.fingerprint import build_finding_identity
from backend.agents.security_agent import review_security
from backend.core.contracts import Finding
from backend.database.session import AsyncSessionLocal
from backend.services.chunking_strategies import ChunkPayload
from backend.services.retrieval_service import lookup_symbol, search_codebase

logger = logging.getLogger(__name__)

MAX_STAGE3_CALLS = 3
MAX_STAGE3_ROUNDS = 1  # At most 1 follow-up Stage 3 pass per batch
DEFAULT_CONTEXT_LIMITS = ContextLimits(
    max_reference_chars=8_000,
    max_chars_per_reference=2_500,
    max_references=6,
    reference_sources=("full_file", "pr_diff"),
)

_SEVERITY_RANK = {
    "critical": 4,
    "high": 3,
    "medium": 2,
    "low": 1,
    "info": 0,
}


def _merge_lists(left: list, right: list) -> list:
    return [*left, *right]


def _is_symbol_visible(symbol: str, shared_prompt: str) -> bool:
    """True if the symbol already has a def/class definition anywhere in the prompt."""
    pattern = rf"\b(?:async\s+def|def|class|function)\s+{re.escape(symbol)}\b"
    return bool(re.search(pattern, shared_prompt))


class ReviewState(TypedDict):
    # Static PR metadata & baseline Stage 1/2 context
    repo_name: str
    pr_number: int
    head_sha: str
    title: str
    description: str | None
    patch_files: list[PatchFile]
    pr_file_keys: list[str]  # ["path@file_sha", ...] for scoping Stage 3 pr_diff lookups
    stage1_2_chunks: list[RetrievedChunk]
    ast_chunks_by_file: Mapping[str, Sequence[ChunkPayload]] | None
    context: ReviewContext

    # Lazy Stage 3 tracking
    stage3_chunks: Annotated[list[RetrievedChunk], _merge_lists]
    stage3_calls_used: int
    stage3_round: int  # 0 = initial pass, 1 = after Stage 3 retry

    # Requests emitted by specialist agents (merged safely across parallel branches)
    requested_symbols: Annotated[list[str], _merge_lists]
    requested_queries: Annotated[list[str], _merge_lists]
    agents_needing_retry: Annotated[list[str], _merge_lists]

    # Findings & health telemetry
    agent_findings: Annotated[list[Finding], _merge_lists]
    failed_agents: Annotated[list[str], _merge_lists]
    merged_findings: list[Finding]
    # Parallel to merged_findings: merged_fingerprints[i] belongs to merged_findings[i]
    merged_fingerprints: list[str]
    # Keyed by fingerprint: {"fingerprint", "anchor_hash", "enclosing_symbol",
    #                        "category_family", "merged_from"}
    finding_identities: dict[str, dict]
    offline: bool


def _prepare_review_node(state: ReviewState) -> dict:
    paths = [pf.path for pf in state["patch_files"]]
    logger.info(
        "Fan-out ready for %s PR #%s (%s) round=%d",
        state["repo_name"],
        state["pr_number"],
        ", ".join(paths),
        state.get("stage3_round", 0),
    )
    return {}


async def _security_node(state: ReviewState) -> dict:
    if state.get("stage3_round", 0) > 0 and "security" not in state.get("agents_needing_retry", []):
        return {}
    try:
        result = await review_security(state["context"])
        updates: dict = {"agent_findings": result.findings}
        if state.get("stage3_round", 0) == 0 and (result.missing_symbols or result.missing_queries):
            updates["requested_symbols"] = result.missing_symbols
            updates["requested_queries"] = result.missing_queries
            updates["agents_needing_retry"] = ["security"]
        logger.info(
            "security_agent round=%d: %d finding(s), %d missing_symbol(s), %d missing_query(s)",
            state.get("stage3_round", 0),
            len(result.findings),
            len(result.missing_symbols),
            len(result.missing_queries),
        )
        return updates
    except Exception as exc:  # noqa: BLE001
        logger.exception("security_agent node failed: %s", exc)
        return {"failed_agents": ["security"]}


async def _edge_case_node(state: ReviewState) -> dict:
    if state.get("stage3_round", 0) > 0 and "edge_case" not in state.get("agents_needing_retry", []):
        return {}
    try:
        result = await review_edge_cases(state["context"])
        updates: dict = {"agent_findings": result.findings}
        if state.get("stage3_round", 0) == 0 and (result.missing_symbols or result.missing_queries):
            updates["requested_symbols"] = result.missing_symbols
            updates["requested_queries"] = result.missing_queries
            updates["agents_needing_retry"] = ["edge_case"]
        logger.info(
            "edge_case_agent round=%d: %d finding(s), %d missing_symbol(s), %d missing_query(s)",
            state.get("stage3_round", 0),
            len(result.findings),
            len(result.missing_symbols),
            len(result.missing_queries),
        )
        return updates
    except Exception as exc:  # noqa: BLE001
        logger.exception("edge_case_agent node failed: %s", exc)
        return {"failed_agents": ["edge_case"]}


def _merge_findings_node(state: ReviewState) -> dict:
    """Fan-in: canonical category family + line-overlap merge (see finding_merge.py)."""
    ctx = state["context"]
    raw = state.get("agent_findings", [])
    deduped, fingerprints, identities = merge_findings(
        raw,
        line_index=ctx.line_anchors,
        symbol_spans_by_file=ctx.symbol_spans,
        identity_fn=build_finding_identity,
        severity_rank=_SEVERITY_RANK,
    )
    logger.info(
        "Fan-in round=%d merged %d raw -> %d unique finding(s); failed_agents=%s",
        state.get("stage3_round", 0),
        len(raw),
        len(deduped),
        state.get("failed_agents", []),
    )
    return {
        "merged_findings": deduped,
        "merged_fingerprints": fingerprints,
        "finding_identities": identities,
    }


def _should_run_stage3(state: ReviewState) -> str:
    if state.get("offline", False):
        return END
    if state.get("stage3_round", 0) >= MAX_STAGE3_ROUNDS:
        return END
    if state.get("stage3_calls_used", 0) >= MAX_STAGE3_CALLS:
        return END
    if not state.get("agents_needing_retry"):
        return END

    shared_prompt = state["context"].shared_prompt
    unseen_symbols = [
        s.strip()
        for s in state.get("requested_symbols", [])
        if s.strip() and not _is_symbol_visible(s.strip(), shared_prompt)
    ]
    has_queries = any(q.strip() for q in state.get("requested_queries", []))
    if unseen_symbols or has_queries:
        return "stage3_retrieval"
    return END


async def _stage3_retrieval_node(state: ReviewState) -> dict:
    """Run bounded Stage 3 lookups using a short-lived AsyncSessionLocal (never shared)."""
    repo_name = state["repo_name"]
    excluded = [f.path for f in state["context"].files]
    pr_file_keys = state.get("pr_file_keys", [])
    shared_prompt = state["context"].shared_prompt
    used = state.get("stage3_calls_used", 0)
    remaining = max(0, MAX_STAGE3_CALLS - used)

    symbols = list(
        dict.fromkeys(
            s.strip()
            for s in state.get("requested_symbols", [])
            if s.strip() and not _is_symbol_visible(s.strip(), shared_prompt)
        )
    )
    queries = list(dict.fromkeys(q.strip() for q in state.get("requested_queries", []) if q.strip()))

    fetched: list[RetrievedChunk] = []
    calls_made = 0

    try:
        async with AsyncSessionLocal() as session:
            for sym in symbols:
                if calls_made >= remaining:
                    break
                fetched.extend(
                    await lookup_symbol(
                        session,
                        repo_name=repo_name,
                        symbol=sym,
                        excluded_files=excluded,
                        sources=("pr_diff", "full_file"),
                        pr_file_keys=pr_file_keys,
                    )
                )
                calls_made += 1

            for q in queries:
                if calls_made >= remaining:
                    break
                fetched.extend(
                    await search_codebase(
                        session,
                        repo_name=repo_name,
                        query_text=q,
                        excluded_files=excluded,
                        sources=("pr_diff", "full_file"),
                        pr_file_keys=pr_file_keys,
                    )
                )
                calls_made += 1
    except Exception as exc:  # noqa: BLE001
        logger.exception("Stage 3 retrieval failed for %s: %s", repo_name, exc)

    logger.info(
        "Stage 3 completed: %d call(s), %d chunk(s) fetched",
        calls_made,
        len(fetched),
    )
    return {
        "stage3_chunks": fetched,
        "stage3_calls_used": used + calls_made,
        "stage3_round": state.get("stage3_round", 0) + 1,
    }


def _rebuild_context_node(state: ReviewState) -> dict:
    """Rebuild ReviewContext once with Stage 1/2 + Stage 3 chunks using the same nonce."""
    combined_chunks = [*state.get("stage1_2_chunks", []), *state.get("stage3_chunks", [])]
    updated_context = build_review_context(
        repo=state["repo_name"],
        pr_number=state["pr_number"],
        head_sha=state["head_sha"],
        title=state["title"],
        description=state["description"],
        files=state["patch_files"],
        retrieved=combined_chunks,
        ast_chunks_by_file=state.get("ast_chunks_by_file"),
        limits=DEFAULT_CONTEXT_LIMITS,
        nonce=state["context"].nonce,
    )
    return {"context": updated_context}


def build_review_graph():
    graph = StateGraph(ReviewState)
    graph.add_node("prepare_review", _prepare_review_node)
    graph.add_node("security_agent", _security_node)
    graph.add_node("edge_case_agent", _edge_case_node)
    graph.add_node("merge_findings", _merge_findings_node)
    graph.add_node("stage3_retrieval", _stage3_retrieval_node)
    graph.add_node("rebuild_context", _rebuild_context_node)

    graph.add_edge(START, "prepare_review")

    # Fan-out: both agents run in parallel on the shared ReviewContext
    graph.add_edge("prepare_review", "security_agent")
    graph.add_edge("prepare_review", "edge_case_agent")

    # Fan-in: merge_findings waits for both parallel branches to complete
    graph.add_edge("security_agent", "merge_findings")
    graph.add_edge("edge_case_agent", "merge_findings")

    # Conditional 1-retry Stage 3 loop
    graph.add_conditional_edges(
        "merge_findings",
        _should_run_stage3,
        {
            "stage3_retrieval": "stage3_retrieval",
            END: END,
        },
    )
    graph.add_edge("stage3_retrieval", "rebuild_context")
    graph.add_edge("rebuild_context", "prepare_review")

    return graph.compile()


REVIEW_GRAPH = build_review_graph()
