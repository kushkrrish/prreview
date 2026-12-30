from __future__ import annotations

import argparse
import ast
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from sqlalchemy import text

from backend.database.session import AsyncSessionLocal
from backend.integrations.github_client import get_pr_files
from backend.settings import settings


def _installation_id() -> int:
    inst = settings.EVAL_GITHUB_INSTALLATION_ID
    if inst is None:
        raise RuntimeError("EVAL_GITHUB_INSTALLATION_ID is missing from .env")
    return inst


def _extract_symbols(source: str) -> list[str]:
    """Extract function/class/call identifier names from Python source via AST."""
    symbols: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return symbols

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbols.append(node.name)
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                symbols.append(alias.name)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                symbols.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                symbols.append(node.func.attr)

    # Deduplicate preserving order
    return list(dict.fromkeys(symbols))


async def _embed_texts(session: Any, texts: list[str]) -> list[list[float]]:
    from backend.services.embedding_strategies import embedding_service

    return await embedding_service.get_embeddings_batch(
        texts,
        input_type="query",
        session=session,
    )


async def _retrieve_on_the_fly(
    session: Any,
    repo: str,
    pr_files: list[Any],
    top_k: int,
) -> list[Any]:
    """
    Fallback for un-ingested PRs: embed changed files on the fly and run
    Stage 1 (symbol lookup) + Stage 2 (hybrid pgvector + FTS RRF).
    """
    from backend.services.retrieval_service import (
        RetrievalConfig,
        _clean_symbols,
        _hybrid_nearest,
        _symbol_graph_lookup,
        merge_hits,
    )

    cfg = RetrievalConfig(max_results=top_k)
    excluded_files = [f.file_path for f in pr_files] if cfg.exclude_pr_files else []

    query_payloads: list[tuple[str, str, list[str]]] = []
    for f in pr_files:
        text_body = getattr(f, "content", None) or getattr(f, "patch", None) or ""
        if not text_body.strip():
            continue
        syms = _extract_symbols(text_body)
        query_payloads.append((f.file_path, text_body, syms))

    if not query_payloads:
        return []

    embeddings = await _embed_texts(session, [t for _, t, _ in query_payloads])

    await session.execute(text(f"SET LOCAL hnsw.ef_search = {int(cfg.ef_search)}"))
    hits: list[Any] = []

    all_symbols = _clean_symbols(
        sorted({sym for _, _, syms in query_payloads for sym in syms}),
        max_items=20,
    )
    hits.extend(
        await _symbol_graph_lookup(session, repo, all_symbols, excluded_files, cfg)
    )

    for (file_path, _, syms), vec in zip(query_payloads, embeddings):
        ext = Path(file_path).suffix.lower()
        hits.extend(
            await _hybrid_nearest(
                session=session,
                repo_name=repo,
                vector=vec,
                symbols=syms,
                excluded_files=excluded_files,
                preferred_ext=ext,
                cfg=cfg,
            )
        )

    return merge_hits(hits, cfg.max_results)


async def fetch_retrieved_paths(
    repo: str,
    pr_number: int,
    top_k: int = 8,
    mode: str = "hybrid",
) -> tuple[list[str], float]:
    """
    Call ONLY the retrieval layer (no LLM graph, no OpenRouter calls).
    Falls back to on-the-fly embedding when a PR has no stored diff embeddings.
    """
    if mode != "hybrid":
        raise ValueError("Only hybrid retrieval is supported")

    inst = _installation_id()
    pr_files = get_pr_files(inst, repo, pr_number)

    t0 = time.perf_counter()
    from backend.services.retrieval_service import RetrievalConfig, retrieve_context

    async with AsyncSessionLocal() as session:
        await session.execute(text("SET TRANSACTION READ ONLY"))
        chunks = await retrieve_context(
            session,
            repo_name=repo,
            changed_files=pr_files,
            config=RetrievalConfig(max_results=top_k),
        )

        # Fallback if PR was not pre-ingested (e.g. PR #15, #16, #17)
        if not chunks and pr_files:
            chunks = await _retrieve_on_the_fly(session, repo, pr_files, top_k)

        await session.rollback()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Deduplicate by file_path while preserving rank order
    seen: set[str] = set()
    ordered_paths: list[str] = []
    for chunk in chunks:
        path = getattr(chunk, "file_path", None) or (
            chunk.get("file_path") if isinstance(chunk, dict) else None
        )
        if path and path not in seen:
            seen.add(path)
            ordered_paths.append(path)

    return ordered_paths, elapsed_ms


def score_retrieval(retrieved: list[str], relevant: list[str]) -> dict[str, Any]:
    """Compute Recall@K, Precision@K, F1, and MRR for a single PR."""
    rel_set = set(relevant)
    ret_set = set(retrieved)

    if not rel_set:
        return {
            "label_status": "unlabeled",
            "retrieved_count": len(retrieved),
            "recall": None,
            "precision": None,
            "f1": None,
            "mrr": None,
            "noise_count": None,
            "missed": [],
            "retrieved": retrieved,
        }

    hits = rel_set & ret_set
    recall = len(hits) / len(rel_set)
    precision = len(hits) / len(ret_set) if ret_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    mrr = 0.0
    for rank, path in enumerate(retrieved, start=1):
        if path in rel_set:
            mrr = 1.0 / rank
            break

    return {
        "label_status": "labeled",
        "retrieved_count": len(retrieved),
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "mrr": mrr,
        "noise_count": len(ret_set - rel_set),
        "missed": sorted(rel_set - ret_set),
        "retrieved": retrieved,
    }


async def run_all(args: argparse.Namespace) -> None:
    results: list[dict[str, Any]] = []

    print(f"\n=== Retrieval Eval (mode={args.mode}, top_k={args.top_k}) ===\n")
    print(f"{'Case':<34} {'Recall@K':>9} {'Prec@K':>8} {'F1':>7} {'MRR':>7} {'Noise':>6} {'Time':>8}")
    print("-" * 86)

    for case_path in args.cases:
        data = json.loads(Path(case_path).read_text(encoding="utf-8"))
        case_id = data.get("id", Path(case_path).stem)
        repo = data["repository"]
        pr_number = data["pr_number"]
        relevant = data.get("retrieval_relevant_paths", [])

        retrieved, elapsed_ms = await fetch_retrieved_paths(
            repo, pr_number, top_k=args.top_k, mode=args.mode
        )
        scores = score_retrieval(retrieved, relevant)
        scores["case_id"] = case_id
        scores["pr_number"] = pr_number
        scores["repository"] = repo
        scores["mode"] = args.mode
        scores["top_k"] = args.top_k
        scores["latency_ms"] = round(elapsed_ms, 1)
        results.append(scores)

        if scores["label_status"] == "unlabeled":
            print(f"{case_id:<34} {'N/A':>9} {'N/A':>8} {'N/A':>7} {'N/A':>7} {'-':>6} {elapsed_ms:>6.0f}ms")
        else:
            print(
                f"{case_id:<34} "
                f"{scores['recall']*100:>8.1f}% "
                f"{scores['precision']*100:>7.1f}% "
                f"{scores['f1']*100:>6.1f}% "
                f"{scores['mrr']:>7.2f} "
                f"{scores['noise_count']:>6} "
                f"{elapsed_ms:>6.0f}ms"
            )

    pos = [r for r in results if r["label_status"] == "labeled"]
    summary: dict[str, Any] = {
        "labeled_positive_cases": len(pos),
        "unlabeled_cases": len(results) - len(pos),
    }
    if pos:
        avg_r = sum(r["recall"] for r in pos) / len(pos)
        avg_p = sum(r["precision"] for r in pos) / len(pos)
        avg_f1 = sum(r["f1"] for r in pos) / len(pos)
        avg_mrr = sum(r["mrr"] for r in pos) / len(pos)
        summary["macro_average"] = {
            "recall": avg_r,
            "precision": avg_p,
            "f1": avg_f1,
            "mrr": avg_mrr,
        }
        print("-" * 86)
        print(f"{'AVG (labeled)':<34} {avg_r*100:>8.1f}% {avg_p*100:>7.1f}% {avg_f1*100:>6.1f}% {avg_mrr:>7.2f}")

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(
            json.dumps(
                {
                    "mode": args.mode,
                    "top_k": args.top_k,
                    "results": results,
                    "summary": summary,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved to {args.save}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-LLM Retrieval Benchmark")
    parser.add_argument("cases", nargs="+", help="Paths to *.expected.json files")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--mode", default="hybrid", help="hybrid")
    parser.add_argument("--save", type=str, default=None, help="Save JSON report path")
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
