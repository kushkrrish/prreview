"""evals/eval_summary.py - turn result files into the table for your final report.

Usage:  python eval_summary.py results/*.json            (prints markdown)
        python eval_summary.py results/*.json --retrieval results/retrieval_hybrid.json > RESULTS.md
Each file is what `eval_runner.py run --out ...` wrote.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def summarize(results: Sequence[Mapping[str, Any]]) -> str:
    rows, sev = [], defaultdict(lambda: [0.0, 0])  # severity -> [sum of hit rates, number of bugs]
    found = total = 0.0
    all_missed, all_flaky = [], []
    fp_total = runs_total = 0.0
    req = tok = lat = 0.0
    for r in results:
        case_name = r.get("case", r.get("case_id", "unknown"))
        cost = r.get("cost_per_run", {})
        per_bug = r.get("per_bug", {})
        n_bugs = len(per_bug)
        found += sum(v["hit_rate"] for v in per_bug.values())
        total += n_bugs
        for name, v in per_bug.items():
            sev[v.get("severity") or "unlabelled"][0] += v["hit_rate"]
            sev[v.get("severity") or "unlabelled"][1] += 1
        all_missed += [f"{case_name}:{b}" for b in r.get("always_missed", [])]
        all_flaky += [f"{case_name}:{b}" for b in r.get("flaky", [])]
        fp_total += r["false_positives_per_run"] * r["runs"]
        runs_total += r["runs"]
        req += cost.get("requests", 0)
        tok += cost.get("tokens", 0)
        lat += cost.get("latency_s", 0)
        rows.append(
            f"| {case_name} | {r['runs']} | {n_bugs or 'clean'} | "
            f"{_pct(r['strict_recall']) if n_bugs else '-'} | {_pct(r['precision'])} | "
            f"{r['false_positives_per_run']:.1f} | {_pct(r['consistency'])} | "
            f"{cost.get('requests', '-')} | {cost.get('tokens', '-')} | {cost.get('latency_s', '-')} |"
        )
    n = max(len(results), 1)
    out = [
        "| Case | Runs | Planted bugs | Found (strict) | Precision | False pos./run | Consistency | Requests/run | Tokens/run | Seconds/run |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
        "",
        f"**Overall:** found {found:.1f} of {total:.0f} planted bugs on average "
        f"({_pct(found / total if total else None)}); {fp_total / runs_total if runs_total else 0:.2f} false positives per run; "
        f"~{req / n:.1f} requests, ~{tok / n:,.0f} tokens, ~{lat / n:.0f}s per case run.",
        "",
        "**By severity:** " + (", ".join(f"{k} {v[0] / v[1]:.0%} ({v[1]} bugs)" for k, v in sorted(sev.items())) or "n/a"),
        f"**Never found:** {', '.join(all_missed) or 'none'}",
        f"**Found only sometimes:** {', '.join(all_flaky) or 'none'}",
    ]
    return "\n".join(out)


def format_retrieval_section(path: str | Path) -> str:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mode = data.get("mode", "hybrid")
    top_k = data.get("top_k", 8)
    results = data.get("results", [])
    summary = data.get("summary", {})
    macro = summary.get("macro_average", {})

    lines = [
        f"\n## Retrieval Evaluation (`mode={mode}`, `top_k={top_k}`)\n",
        f"| Case | PR | Recall@{top_k} | Precision@{top_k} | F1 | MRR | Noise | Latency |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for r in results:
        if r.get("label_status") != "labeled":
            lines.append(
                f"| {r['case_id']} | #{r['pr_number']} | N/A (unlabeled) | "
                f"N/A | N/A | N/A | N/A | {r['latency_ms']:.0f} ms |"
            )
        else:
            lines.append(
                f"| {r['case_id']} | #{r['pr_number']} "
                f"| {r['recall']*100:.1f}% "
                f"| {r['precision']*100:.1f}% "
                f"| {r['f1']*100:.1f}% "
                f"| {r['mrr']:.2f} "
                f"| {r['noise_count']} "
                f"| {r['latency_ms']:.0f} ms |"
            )

    if macro:
        lines.append(
            f"| **Macro Avg** | *{summary.get('labeled_positive_cases', 0)} labeled* "
            f"| **{macro['recall']*100:.1f}%** "
            f"| **{macro['precision']*100:.1f}%** "
            f"| **{macro['f1']*100:.1f}%** "
            f"| **{macro['mrr']:.2f}** | - | - |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate markdown evaluation summary.")
    parser.add_argument("files", nargs="+", type=Path, help="Result JSON files from eval_runner.py")
    parser.add_argument(
        "--retrieval",
        type=Path,
        default=None,
        help="Optional retrieval eval JSON (e.g. evals/results/retrieval_hybrid.json)",
    )
    args = parser.parse_args()

    print(summarize([json.loads(p.read_text(encoding="utf-8")) for p in args.files]))
    if args.retrieval:
        print(format_retrieval_section(args.retrieval))


if __name__ == "__main__":
    main()
