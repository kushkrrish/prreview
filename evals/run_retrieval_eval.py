"""Evaluate indexed PR retrieval without invoking review agents or writing data."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import text

from evals.eval_score import Case, score_retrieval_chunks
from evals.run_eval import REPO_NAME, PR_NUMBER, _fetch_pr, _installation_id, _load_case


def _chunk_record(chunk: Any) -> dict[str, Any]:
    return {
        "file_path": chunk.file_path,
        "source": chunk.source,
        "chunk_index": chunk.chunk_index,
        "similarity": chunk.similarity,
        "chars": len(chunk.content),
        "content": chunk.content,
    }


async def run_retrieval_eval(case: Case, k: int) -> dict[str, Any]:
    from backend.agents.context_builder import PatchFile, build_review_context, select_references
    from backend.agents.review_graph import DEFAULT_CONTEXT_LIMITS
    from backend.database.session import AsyncSessionLocal
    from backend.services.review_service import BATCH_DIFF_CHARS, _make_batches
    from backend.services.retrieval_service import RetrievalConfig, retrieve_context

    repo_name = case.repository or REPO_NAME
    pr_number = case.pr_number or PR_NUMBER
    files, head_sha, title, description = _fetch_pr(
        _installation_id(), repo_name, pr_number
    )
    patch_files = [
        PatchFile(f.file_path, f.patch, f.status, content=f.content)
        for f in files
    ]
    changed_by_path = {f.file_path: f for f in files}
    batches = _make_batches(patch_files, max_batch_chars=BATCH_DIFF_CHARS)

    candidate_records: list[dict[str, Any]] = []
    selected_records: list[dict[str, Any]] = []
    batch_results: list[dict[str, Any]] = []
    context_snapshots: list[dict[str, Any]] = []
    retrieval_config = RetrievalConfig(
        neighbors_per_query=4,
        max_results=8,
        exclude_pr_files=True,
    )
    captured_at = datetime.now(timezone.utc)

    for batch_number, batch in enumerate(batches, start=1):
        async with AsyncSessionLocal() as session:
            await session.execute(text("SET TRANSACTION READ ONLY"))
            candidates = await retrieve_context(
                session,
                repo_name=repo_name,
                changed_files=[
                    changed_by_path[item.path]
                    for item in batch
                    if item.path in changed_by_path
                ],
                config=retrieval_config,
            )
            await session.rollback()

        changed_paths = {item.path for item in batch}
        candidates = [
            item for item in candidates
            if item.file_path not in changed_paths
        ]
        candidates.sort(key=lambda item: item.similarity, reverse=True)

        context = build_review_context(
            repo=repo_name,
            pr_number=pr_number,
            head_sha=head_sha,
            title=title,
            description=description,
            files=batch,
            retrieved=candidates,
            limits=DEFAULT_CONTEXT_LIMITS,
        )
        selected = select_references(candidates, DEFAULT_CONTEXT_LIMITS)
        candidate_records.extend(_chunk_record(item) for item in candidates)
        selected_records.extend(_chunk_record(item) for item in selected)
        context_snapshots.append(
            {
                "batch": batch_number,
                "reference_paths": context.reference_paths,
                "shared_prompt": context.shared_prompt,
            }
        )

        batch_results.append(
            {
                "batch": batch_number,
                "changed_paths": sorted(changed_paths),
                "candidate_count": len(candidates),
                "selected_count": len(selected),
                "selected_prompt_reference_count": len(context.reference_paths),
            }
        )

    candidate_score = score_retrieval_chunks(case.retrieval_judgments, candidate_records, k)
    selected_score = score_retrieval_chunks(
        case.retrieval_judgments,
        selected_records,
        min(k, len(selected_records)),
    )
    judgment_by_key = {
        (item.file_path, item.source, item.chunk_index): item
        for item in case.retrieval_judgments
    }

    def annotate_judgment(record: dict[str, Any]) -> dict[str, Any]:
        key = (record["file_path"], record["source"], record["chunk_index"])
        judgment = judgment_by_key.get(key)
        return {
            **record,
            "judgment": (
                "relevant" if judgment.relevant else "irrelevant"
            ) if judgment else "unjudged",
            "note": judgment.note if judgment else "",
        }

    ranked_candidates = [annotate_judgment(record) for record in candidate_records]
    selected_context_chunks = [
        annotate_judgment(record) for record in selected_records
    ]

    return {
        "snapshot_version": 1,
        "captured_at_utc": captured_at.isoformat(),
        "snapshot_scope": (
            "Retrieved candidate chunks, selected reference chunks, and the shared "
            "PR-context prompt built by this evaluator. Agent-specific system prompts "
            "and later review-service additions are not included."
        ),
        "case_id": case.id,
        "repository": repo_name,
        "pr_number": pr_number,
        "head_sha": head_sha,
        "database_access": "read-only",
        "review_agents_called": False,
        "comments_posted": False,
        "retrieval_config": asdict(retrieval_config),
        "context_limits": asdict(DEFAULT_CONTEXT_LIMITS),
        "k": k,
        "judgment_scope_note": (
            "Recall is measured only against manually judged chunks, not every relevant "
            "chunk in the repository index."
        ),
        "judged_relevant_total": sum(item.relevant for item in case.retrieval_judgments),
        "judged_irrelevant_total": sum(not item.relevant for item in case.retrieval_judgments),
        "candidate_metrics": candidate_score,
        "selected_context_metrics": selected_score,
        "batches": batch_results,
        "context_snapshots": context_snapshots,
        "ranked_candidates": ranked_candidates,
        "selected_context_chunks": selected_context_chunks,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score retrieved PR context only; no review agents or database writes."
    )
    parser.add_argument("case", nargs="?", default="evals/cases/pr8.expected.json")
    parser.add_argument("--k", type=int, default=8, help="Candidate rank cutoff (default: 8).")
    parser.add_argument(
        "--save",
        help="Snapshot JSON path (default: unique timestamped file under evals/results/).",
    )
    args = parser.parse_args()
    if args.k < 1:
        parser.error("k must be at least 1")
    return args


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    result = await run_retrieval_eval(_load_case(Path(args.case)), args.k)
    print(
        f"Retrieval evaluation: {result['case_id']} head={result['head_sha'][:12]} "
        f"DB={result['database_access']} agents={result['review_agents_called']} "
        f"comments={result['comments_posted']}"
    )
    for batch in result["batches"]:
        print(
            f"batch={batch['batch']} candidates={batch['candidate_count']} "
            f"selected_chunks={batch['selected_count']} "
            f"prompt_references={batch['selected_prompt_reference_count']}"
        )
    for label, metrics in (
        ("candidates", result["candidate_metrics"]),
        ("selected_context", result["selected_context_metrics"]),
    ):
        precision = metrics["precision_at_k"]
        recall = metrics["recall_of_judged_relevant_at_k"]
        print(
            f"{label}@{metrics['k']}: precision="
            f"{precision:.1%}" if precision is not None else f"{label}@{metrics['k']}: precision=unavailable",
            end="",
        )
        print(
            f" recall_of_judged_relevant="
            f"{recall:.1%}" if recall is not None else " recall_of_judged_relevant=unavailable"
        )
        print(
            f"  judged={metrics['judged_in_top_k']}/{metrics['returned_chunks']} "
            f"unjudged_in_top_k={metrics['unjudged_in_top_k']} "
            f"relevant={metrics['relevant_in_top_k']}/"
            f"{metrics['judged_relevant_total']}"
        )
    print(result["judgment_scope_note"])
    for index, chunk in enumerate(result["ranked_candidates"], start=1):
        print(
            f"rank={index} judgment={chunk['judgment']} score={chunk['similarity']:.3f} "
            f"{chunk['file_path']} source={chunk['source']} "
            f"chunk={chunk['chunk_index']} chars={chunk['chars']} "
            f"note={chunk['note']}"
        )

    safe_case_id = re.sub(r"[^A-Za-z0-9_-]+", "_", result["case_id"]).strip("_") or "case"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = (
        Path(args.save)
        if args.save
        else Path("evals/results") / f"{safe_case_id}_retrieval_{timestamp}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Saved retrieval snapshot to {output}")
    return result


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
