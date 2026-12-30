"""Pure-Python scoring for repeatable PR-review evaluations."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class Expected:
    id: str
    file: str
    line_start: int
    line_end: int
    families: tuple[str, ...] = ()
    agent: str = ""
    severity: str = ""
    note: str = ""


@dataclass(frozen=True)
class Extra:
    file: str
    line_start: int
    line_end: int
    note: str = ""


@dataclass(frozen=True)
class RetrievalJudgment:
    file_path: str
    source: str
    chunk_index: int
    relevant: bool
    note: str = ""


@dataclass
class Case:
    id: str
    expected: list[Expected] = field(default_factory=list)
    extras: list[Extra] = field(default_factory=list)
    clean: bool = False
    retrieval_relevant_paths: list[str] = field(default_factory=list)
    retrieval_judgments: list[RetrievalJudgment] = field(default_factory=list)
    repository: str | None = None
    pr_number: int | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Case":
        return cls(
            id=data["id"],
            expected=[
                Expected(
                    id=item["id"], file=item["file"],
                    line_start=item["line_start"], line_end=item["line_end"],
                    families=tuple(item.get("families", ())),
                    agent=item.get("agent", ""), severity=item.get("severity", ""),
                    note=item.get("note", ""),
                )
                for item in data.get("expected", [])
            ],
            extras=[
                Extra(
                    file=item["file"], line_start=item["line_start"],
                    line_end=item["line_end"], note=item.get("note", ""),
                )
                for item in data.get("extras", [])
            ],
            clean=bool(data.get("clean", False)),
            retrieval_relevant_paths=data.get("retrieval_relevant_paths", []),
            retrieval_judgments=[
                RetrievalJudgment(
                    file_path=item["file_path"],
                    source=item["source"],
                    chunk_index=item["chunk_index"],
                    relevant=item["relevant"],
                    note=item.get("note", ""),
                )
                for item in data.get("retrieval_judgments", [])
            ],
            repository=data.get("repository"),
            pr_number=data.get("pr_number"),
        )


@dataclass
class RunScore:
    bug_status: dict[str, str]
    false_positives: int
    duplicates: int
    accepted_extras: int
    total_findings: int
    expected_total: int = 0
    false_positive_examples: list[dict[str, Any]] = field(default_factory=list)

    @property
    def hits(self) -> int:
        return sum(status == "hit" for status in self.bug_status.values())

    @property
    def partial(self) -> int:
        return sum(status == "location" for status in self.bug_status.values())

    @property
    def strict_recall(self) -> float:
        return self.hits / self.expected_total if self.expected_total else 1.0

    @property
    def lenient_recall(self) -> float:
        return (self.hits + self.partial) / self.expected_total if self.expected_total else 1.0

    @property
    def precision(self) -> float:
        # Location-only matches and accepted extras are useful, non-spurious reports.
        useful = self.hits + self.partial + self.accepted_extras
        return useful / self.total_findings if self.total_findings else 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bug_status": self.bug_status,
            "false_positives": self.false_positives,
            "duplicates": self.duplicates,
            "accepted_extras": self.accepted_extras,
            "total_findings": self.total_findings,
            "expected_total": self.expected_total,
            "strict_recall": self.strict_recall,
            "lenient_recall": self.lenient_recall,
            "precision": self.precision,
            "false_positive_examples": self.false_positive_examples,
        }


def _range_overlap(left_start: int, left_end: int, right_start: int, right_end: int, tol: int = 0) -> bool:
    return left_start <= right_end + tol and right_start <= left_end + tol


def _finding_fields(finding: dict[str, Any]) -> tuple[str, int, int, str]:
    return (
        str(finding.get("file_path", finding.get("file", ""))),
        int(finding["line_start"]),
        int(finding.get("line_end", finding["line_start"])),
        str(finding.get("category", "")),
    )


def _near_expected(finding: dict[str, Any], expected: Expected, tol: int) -> bool:
    file_path, start, end, _ = _finding_fields(finding)
    return file_path == expected.file and _range_overlap(start, end, expected.line_start, expected.line_end, tol)


def _family_matches(finding: dict[str, Any], expected: Expected) -> bool:
    return not expected.families or _finding_fields(finding)[3] in expected.families


def _maximum_matching(
    expected_indices: list[int],
    finding_indices: list[int],
    matches: Callable[[int, int], bool],
) -> dict[int, int]:
    """Return a maximum one-to-one assignment from expected bugs to findings."""
    finding_to_expected: dict[int, int] = {}

    def assign(expected_index: int, seen: set[int]) -> bool:
        for finding_index in finding_indices:
            if finding_index in seen or not matches(expected_index, finding_index):
                continue
            seen.add(finding_index)
            previous = finding_to_expected.get(finding_index)
            if previous is None or assign(previous, seen):
                finding_to_expected[finding_index] = expected_index
                return True
        return False

    for expected_index in expected_indices:
        assign(expected_index, set())
    return {expected_index: finding_index for finding_index, expected_index in finding_to_expected.items()}


def score_run(case: Case, findings: Iterable[dict[str, Any]], tol: int = 2) -> RunScore:
    """Score findings using one-to-one strict matching and explicit partial credit."""
    predicted = list(findings)
    statuses = {item.id: "miss" for item in case.expected}
    used_findings: set[int] = set()
    credited: list[Expected] = []

    if case.clean:
        return RunScore(
            bug_status=statuses,
            false_positives=len(predicted),
            duplicates=0,
            accepted_extras=0,
            total_findings=len(predicted),
            expected_total=len(case.expected),
            false_positive_examples=predicted,
        )

    expected_indices = list(range(len(case.expected)))
    finding_indices = list(range(len(predicted)))

    # Strict category + tolerant location matches, with maximum-cardinality
    # assignment so an ambiguous finding does not steal another bug's only match.
    hit_matches = _maximum_matching(
        expected_indices,
        finding_indices,
        lambda expected_index, finding_index: (
            _near_expected(predicted[finding_index], case.expected[expected_index], tol)
            and _family_matches(predicted[finding_index], case.expected[expected_index])
        ),
    )
    for expected_index, finding_index in hit_matches.items():
        expected = case.expected[expected_index]
        statuses[expected.id] = "hit"
        used_findings.add(finding_index)
        credited.append(expected)

    # A wrong family receives partial credit only at an exactly overlapping line.
    partial_matches = _maximum_matching(
        [index for index, expected in enumerate(case.expected) if statuses[expected.id] == "miss"],
        [index for index in finding_indices if index not in used_findings],
        lambda expected_index, finding_index: (
            _near_expected(predicted[finding_index], case.expected[expected_index], 0)
            and not _family_matches(predicted[finding_index], case.expected[expected_index])
        ),
    )
    for expected_index, finding_index in partial_matches.items():
        expected = case.expected[expected_index]
        statuses[expected.id] = "location"
        used_findings.add(finding_index)
        credited.append(expected)

    duplicates = accepted_extras = false_positives = 0
    examples: list[dict[str, Any]] = []
    for index, finding in enumerate(predicted):
        if index in used_findings:
            continue
        if any(_near_expected(finding, expected, tol) for expected in credited):
            duplicates += 1
        elif any(
            _finding_fields(finding)[0] == extra.file
            and _range_overlap(_finding_fields(finding)[1], _finding_fields(finding)[2], extra.line_start, extra.line_end, tol)
            for extra in case.extras
        ):
            accepted_extras += 1
        else:
            false_positives += 1
            examples.append(finding)

    return RunScore(
        bug_status=statuses,
        false_positives=false_positives,
        duplicates=duplicates,
        accepted_extras=accepted_extras,
        total_findings=len(predicted),
        expected_total=len(case.expected),
        false_positive_examples=examples,
    )


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def aggregate(case: Case, runs: list[RunScore]) -> dict[str, Any]:
    found_sets = [
        {bug for bug, status in run.bug_status.items() if status in {"hit", "location"}}
        for run in runs
    ]
    jaccards = []
    for left, right in combinations(found_sets, 2):
        jaccards.append(len(left & right) / len(left | right) if left | right else 1.0)

    per_bug = {}
    for expected in case.expected:
        statuses = [run.bug_status.get(expected.id, "miss") for run in runs]
        per_bug[expected.id] = {
            "hit_rate": _mean(status == "hit" for status in statuses),
            "found_rate": _mean(status in {"hit", "location"} for status in statuses),
        }
    return {
        "case_id": case.id,
        "runs": len(runs),
        "strict_recall": _mean(run.strict_recall for run in runs),
        "lenient_recall": _mean(run.lenient_recall for run in runs),
        "precision": _mean(run.precision for run in runs),
        "false_positives_per_run": _mean(run.false_positives for run in runs),
        "duplicates_per_run": _mean(run.duplicates for run in runs),
        "consistency": _mean(jaccards) if jaccards else 1.0,
        "per_bug": per_bug,
        "always_missed": [bug for bug, stats in per_bug.items() if stats["found_rate"] == 0],
        "flaky": [bug for bug, stats in per_bug.items() if 0 < stats["found_rate"] < 1],
        "false_positive_examples": [example for run in runs for example in run.false_positive_examples],
        "run_scores": [run.to_dict() for run in runs],
    }


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    baseline = a.get("per_bug", {})
    candidate = b.get("per_bug", {})
    deltas = {
        bug: candidate.get(bug, {}).get("hit_rate", 0.0) - baseline.get(bug, {}).get("hit_rate", 0.0)
        for bug in baseline.keys() | candidate.keys()
    }
    return {
        "improved": sorted(bug for bug, delta in deltas.items() if delta > 0),
        "regressed": sorted(bug for bug, delta in deltas.items() if delta < 0),
        "deltas": deltas,
    }


def score_retrieval(
    relevant_paths: Iterable[str],
    retrieved_paths: Iterable[str],
) -> dict[str, float | int | None]:
    """Score path-level retrieval only when the case has explicit relevance labels."""
    relevant = set(relevant_paths)
    retrieved = set(retrieved_paths)
    if not relevant:
        return {
            "relevant_paths": 0,
            "retrieved_paths": len(retrieved),
            "relevant_retrieved": 0,
            "precision": None,
            "recall": None,
            "f1": None,
        }
    relevant_retrieved = len(relevant & retrieved)
    precision = relevant_retrieved / len(retrieved) if retrieved else 0.0
    recall = relevant_retrieved / len(relevant)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "relevant_paths": len(relevant),
        "retrieved_paths": len(retrieved),
        "relevant_retrieved": relevant_retrieved,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def score_retrieval_chunks(
    judgments: Iterable[RetrievalJudgment],
    chunks: Iterable[dict[str, Any]],
    k: int,
) -> dict[str, Any]:
    """Score ranked chunks; recall is explicitly limited to the manually judged set."""
    judged = {
        (item.file_path, item.source, item.chunk_index): item.relevant
        for item in judgments
    }
    ranked: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for chunk in chunks:
        key = (chunk["file_path"], chunk["source"], int(chunk["chunk_index"]))
        if key not in seen:
            ranked.append(chunk)
            seen.add(key)

    top = ranked[:k]
    top_keys = [
        (item["file_path"], item["source"], int(item["chunk_index"]))
        for item in top
    ]
    judged_top = [key for key in top_keys if key in judged]
    relevant_top = [key for key in judged_top if judged[key]]
    total_judged_relevant = sum(judged.values())
    precision = (
        len(relevant_top) / len(top)
        if top and len(judged_top) == len(top)
        else None
    )
    recall = (
        len(relevant_top) / total_judged_relevant
        if total_judged_relevant
        else None
    )
    return {
        "k": k,
        "returned_chunks": len(ranked),
        "judged_in_top_k": len(judged_top),
        "unjudged_in_top_k": len(top) - len(judged_top),
        "relevant_in_top_k": len(relevant_top),
        "judged_relevant_total": total_judged_relevant,
        "precision_at_k": precision,
        "recall_of_judged_relevant_at_k": recall,
        "missed_judged_relevant": [
            {
                "file_path": file_path,
                "source": source,
                "chunk_index": chunk_index,
            }
            for file_path, source, chunk_index in judged
            if judged[(file_path, source, chunk_index)] and
            (file_path, source, chunk_index) not in top_keys
        ],
    }


def format_report(agg: dict[str, Any], cost: dict[str, Any] | None = None) -> str:
    lines = [
        f"Evaluation: {agg['case_id']} ({agg['runs']} run(s))",
        "| Metric | Value |",
        "|---|---:|",
        f"| Strict recall | {agg['strict_recall']:.1%} |",
        f"| Lenient recall | {agg['lenient_recall']:.1%} |",
        f"| Precision | {agg['precision']:.1%} |",
        f"| False positives / run | {agg['false_positives_per_run']:.2f} |",
        f"| Duplicates / run | {agg['duplicates_per_run']:.2f} |",
        f"| Consistency (Jaccard) | {agg['consistency']:.1%} |",
        f"| Always missed | {', '.join(agg['always_missed']) or '-'} |",
        f"| Flaky | {', '.join(agg['flaky']) or '-'} |",
    ]
    if cost:
        lines.append(f"| Cost | {cost} |")
    per_bug = agg.get("per_bug", {})
    if per_bug:
        lines.extend(("", "| Bug | Hit rate | Found rate |", "|---|---:|---:|"))
        lines.extend(
            f"| {bug} | {stats['hit_rate']:.1%} | {stats['found_rate']:.1%} |"
            for bug, stats in per_bug.items()
        )
    return "\n".join(lines)
