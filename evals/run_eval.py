"""Run repeatable, non-persisting evaluations against a GitHub pull request."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

from evals.eval_score import Case, aggregate, compare, format_report, score_retrieval, score_run


REPO_NAME = "kushkrrish/HR_RAG"
PR_NUMBER = 8


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _fmt_delta_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.1%}"


def _installation_id() -> int:
    from backend.settings import settings

    value = (
        os.getenv("EVAL_GITHUB_INSTALLATION_ID")
        or os.getenv("GITHUB_INSTALLATION_ID")
        or settings.EVAL_GITHUB_INSTALLATION_ID
    )
    if not value:
        raise RuntimeError(
            "Set EVAL_GITHUB_INSTALLATION_ID (or GITHUB_INSTALLATION_ID) to the "
            "GitHub App installation id in the environment or .env file for kushkrrish/HR_RAG."
        )
    return int(value)


def _load_case(path: Path) -> Case:
    with path.open(encoding="utf-8") as handle:
        return Case.from_dict(json.load(handle))


def _fetch_pr(
    installation_id: int,
    repo_name: str = REPO_NAME,
    pr_number: int = PR_NUMBER,
) -> tuple[list[Any], str, str, str | None]:
    # Reuse the production client solely for read-only GitHub API requests.
    from backend.integrations.github_client import _get_installation_client, get_pr_files

    client = _get_installation_client(installation_id)
    pull_request = client.get_repo(repo_name).get_pull(pr_number)
    files = get_pr_files(installation_id, repo_name, pr_number)
    return files, pull_request.head.sha, pull_request.title, pull_request.body


async def _run_once(
    files: list[Any],
    head_sha: str,
    title: str,
    description: str | None,
    retrieval_mode: str,
    repo_name: str,
    pr_number: int,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    from backend.services.review_service import _review_chunks

    kwargs = {
        "repo_name": repo_name,
        "pr_number": pr_number,
        "title": title,
        "description": description,
        "head_sha": head_sha,
        "changed_files": files,
        "offline": True,
    }
    if retrieval_mode == "indexed":
        from backend.database.session import AsyncSessionLocal

        async with AsyncSessionLocal() as session:
            stats = await _review_chunks(session, **kwargs, read_only_retrieval=True)
    else:
        stats = await _review_chunks(None, **kwargs)

    findings = []
    for finding, meta in stats["merged_by_fp"].values():
        findings.append(
            {
                "file_path": finding.file_path,
                "line_start": finding.line_start,
                "line_end": finding.line_end,
                "category": meta.get("category_family", ""),
                "summary": finding.summary,
            }
        )
    return findings, sorted(set(stats["failed_agents"])), stats


def _mode_summary(case: Case, scores: list[Any], run_details: list[dict[str, Any]]) -> dict[str, Any]:
    result = aggregate(case, scores)
    all_candidates = sorted({
        path for detail in run_details for path in detail["retrieval_candidate_paths"]
    })
    all_selected = sorted({
        path for detail in run_details for path in detail["selected_reference_paths"]
    })
    stage_names = ("retrieval", "context", "static_analysis", "graph", "cross_file", "total")
    timings = {
        stage: round(
            sum(detail["timings_ms"].get(stage, 0) for detail in run_details) / len(run_details)
        )
        if run_details else 0
        for stage in stage_names
    }
    relevance_runs = [
        score_retrieval(case.retrieval_relevant_paths, detail["selected_reference_paths"])
        for detail in run_details
    ]
    relevance_metrics = {
        name: (
            sum(metric[name] for metric in relevance_runs) / len(relevance_runs)
            if relevance_runs and all(metric[name] is not None for metric in relevance_runs)
            else None
        )
        for name in ("precision", "recall", "f1")
    }
    retrieval = {
        "candidate_chunks_per_run": (
            sum(detail["retrieval_candidates"] for detail in run_details) / len(run_details)
            if run_details else 0.0
        ),
        "selected_chunks_per_run": (
            sum(detail["selected_reference_chunks"] for detail in run_details) / len(run_details)
            if run_details else 0.0
        ),
        "candidate_paths_union": all_candidates,
        "selected_reference_paths_union": all_selected,
        "selected_candidate_path_rate": (
            len(set(all_candidates) & set(all_selected)) / len(all_candidates)
            if all_candidates else None
        ),
        "relevance": {
            **score_retrieval(case.retrieval_relevant_paths, all_selected),
            "mean_per_run": relevance_metrics,
        },
        "relevance_note": (
            "Add retrieval_relevant_paths to this case to calculate retrieval precision/recall."
            if not case.retrieval_relevant_paths else None
        ),
    }
    result["timings_ms_average"] = timings
    result["retrieval"] = retrieval
    return result


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    case = _load_case(Path(args.case))
    installation_id = _installation_id()
    repo_name = case.repository or REPO_NAME
    pr_number = case.pr_number or PR_NUMBER
    files, head_sha, title, description = _fetch_pr(installation_id, repo_name, pr_number)
    modes = ["offline", "indexed"] if args.retrieval_mode == "both" else [args.retrieval_mode]
    scores_by_mode: dict[str, list[Any]] = {mode: [] for mode in modes}
    details_by_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}

    for number in range(1, args.runs + 1):
        for mode in modes:
            started = time.perf_counter()
            findings, failed_agents, stats = await _run_once(
                files, head_sha, title, description, mode, repo_name, pr_number
            )
            total_ms = int((time.perf_counter() - started) * 1000)
            score = score_run(case, findings)
            scores_by_mode[mode].append(score)
            details = {
                "retrieval_candidates": stats["retrieval_candidates"],
                "retrieval_candidate_paths": stats["retrieval_candidate_paths"],
                "selected_reference_chunks": stats["selected_reference_chunks"],
                "selected_reference_paths": stats["selected_reference_paths"],
                "timings_ms": stats["timings_ms"],
                "failed_agents": failed_agents,
                "total_ms": total_ms,
            }
            details_by_mode[mode].append(details)

            timings = stats["timings_ms"]
            bottleneck = max(
                ("retrieval", "context", "static_analysis", "graph", "cross_file"),
                key=lambda stage: timings.get(stage, 0),
            )
            print(
                f"run {number}/{args.runs} mode={mode}: "
                f"strict_recall={_fmt_pct(score.strict_recall)} "
                f"precision={_fmt_pct(score.precision)} "
                f"duplicates={score.duplicates} false_positives={score.false_positives} "
                f"retrieval_candidates={stats['retrieval_candidates']} "
                f"selected_chunks={stats['selected_reference_chunks']} "
                f"selected_paths={len(stats['selected_reference_paths'])} total_ms={total_ms} "
                f"failed_agents={failed_agents}"
            )
            print(
                f"EVAL_BOTTLENECK mode={mode} total_ms={total_ms} "
                f"retrieval_ms={timings.get('retrieval', 0)} "
                f"context_ms={timings.get('context', 0)} "
                f"static_analysis_ms={timings.get('static_analysis', 0)} "
                f"graph_ms={timings.get('graph', 0)} "
                f"cross_file_ms={timings.get('cross_file', 0)} "
                f"bottleneck={bottleneck}:{timings.get(bottleneck, 0)}ms"
            )

    mode_results = {
        mode: _mode_summary(case, scores_by_mode[mode], details_by_mode[mode])
        for mode in modes
    }
    primary_mode = "indexed" if "indexed" in mode_results else modes[0]
    result = dict(mode_results[primary_mode])
    result["modes"] = mode_results
    result["retrieval_mode"] = args.retrieval_mode
    if "offline" in mode_results and "indexed" in mode_results:
        offline = mode_results["offline"]
        indexed = mode_results["indexed"]
        offline_precision = offline["precision"]
        indexed_precision = indexed["precision"]
        result["retrieval_impact"] = {
            "strict_recall_delta": indexed["strict_recall"] - offline["strict_recall"],
            "precision_delta": (
                indexed_precision - offline_precision
                if indexed_precision is not None and offline_precision is not None
                else None
            ),
            "per_bug": compare(offline, indexed),
        }

    result["repository"] = repo_name
    result["pr_number"] = pr_number
    result["head_sha"] = head_sha
    for mode in modes:
        print(f"\n{mode.upper()} REVIEW")
        print(format_report(mode_results[mode]))
        timings = mode_results[mode]["timings_ms_average"]
        bottleneck = max(
            ("retrieval", "context", "static_analysis", "graph", "cross_file"),
            key=lambda stage: timings.get(stage, 0),
        )
        print(
            f"Average bottleneck ({mode}): {bottleneck} "
            f"({timings.get(bottleneck, 0)}ms)"
        )
        retrieval = mode_results[mode]["retrieval"]
        print(
            f"Retrieval ({mode}): candidate_chunks/run={retrieval['candidate_chunks_per_run']:.1f}, "
            f"selected_chunks/run={retrieval['selected_chunks_per_run']:.1f}, "
            f"candidate_paths={len(retrieval['candidate_paths_union'])}, "
            f"selected_paths={len(retrieval['selected_reference_paths_union'])}, "
            f"selected_path_rate={retrieval['selected_candidate_path_rate']}"
        )
        if retrieval["relevance_note"]:
            print(f"Retrieval relevance: {retrieval['relevance_note']}")
    if "retrieval_impact" in result:
        impact = result["retrieval_impact"]
        print(
            "\nRETRIEVAL_IMPACT "
            f"strict_recall_delta={_fmt_delta_pct(impact['strict_recall_delta'])} "
            f"precision_delta={_fmt_delta_pct(impact['precision_delta'])} "
            f"improved={impact['per_bug']['improved']} "
            f"regressed={impact['per_bug']['regressed']}"
        )
    if args.save:
        output = Path(args.save)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Saved aggregate result to {output}")
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a non-persisting PR-review evaluation.")
    parser.add_argument("case", nargs="?", default="evals/cases/pr8.expected.json")
    parser.add_argument("runs", nargs="?", type=int, default=3)
    parser.add_argument("--save", help="Path for aggregate JSON output.")
    parser.add_argument(
        "--retrieval-mode",
        choices=("offline", "indexed", "both"),
        default="both",
        help="Compare DB-free review with read-only indexed retrieval (default: both).",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("runs must be at least 1")
    return args


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
