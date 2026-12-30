import json
from pathlib import Path

from evals.eval_score import (
    Case,
    Expected,
    Extra,
    RetrievalJudgment,
    score_retrieval,
    score_retrieval_chunks,
    score_run,
)


def test_holdout_cases_pr18_through_pr21_use_supported_schema():
    cases_dir = Path(__file__).parent / "cases"
    cases = {
        pr_number: Case.from_dict(
            json.loads((cases_dir / f"pr{pr_number}.expected.json").read_text(encoding="utf-8"))
        )
        for pr_number in range(18, 22)
    }

    assert [item.id for item in cases[18].expected] == ["PR18-001", "PR18-002", "PR18-003"]
    assert [item.id for item in cases[19].expected] == ["PR19-001", "PR19-002", "PR19-003"]
    assert [item.id for item in cases[20].expected] == ["PR20-001", "PR20-002"]
    assert cases[21].clean
    assert cases[21].expected == []


def test_pr18_expected_matches_findings_from_holdout_result():
    cases_dir = Path(__file__).parent / "cases"
    case = Case.from_dict(
        json.loads((cases_dir / "pr18.expected.json").read_text(encoding="utf-8"))
    )
    findings = [
        {
            "file_path": "app/handler/vendor_sync.py",
            "line_start": 7,
            "line_end": 13,
            "category": "authz",
        },
        {
            "file_path": "app/handler/vendor_sync.py",
            "line_start": 14,
            "line_end": 15,
            "category": "error_handling",
        },
        {
            "file_path": "app/handler/vendor_sync.py",
            "line_start": 20,
            "line_end": 22,
            "category": "data_integrity",
        },
    ]

    score = score_run(case, findings)

    assert set(score.bug_status.values()) == {"hit"}
    assert score.false_positives == 0


def finding(file_path, line, category="security"):
    return {"file_path": file_path, "line_start": line, "line_end": line, "category": category, "summary": "test"}


def test_one_finding_can_credit_only_one_adjacent_bug():
    case = Case("adjacent", [Expected("one", "a.py", 44, 44), Expected("two", "a.py", 45, 45)])
    score = score_run(case, [finding("a.py", 44)])
    assert score.hits == 1
    assert score.bug_status == {"one": "hit", "two": "miss"}


def test_matching_uses_second_candidate_to_credit_both_bugs():
    case = Case(
        "ambiguous",
        [Expected("one", "a.py", 10, 10), Expected("two", "a.py", 12, 12)],
    )
    score = score_run(case, [finding("a.py", 11), finding("a.py", 9)])
    assert score.hits == 2


def test_location_partial_credit_requires_exact_overlap():
    case = Case("location", [Expected("bug", "a.py", 10, 10, ("crypto",))])
    near = score_run(case, [finding("a.py", 12, "other")])
    exact = score_run(case, [finding("a.py", 10, "other")])
    assert near.bug_status["bug"] == "miss"
    assert exact.bug_status["bug"] == "location"


def test_duplicates_and_extras_are_not_false_positives():
    case = Case(
        "extras",
        [Expected("bug", "a.py", 10, 10, ("crypto",))],
        [Extra("b.py", 20, 20)],
    )
    score = score_run(case, [finding("a.py", 10, "crypto"), finding("a.py", 11, "crypto"), finding("b.py", 20)])
    assert score.duplicates == 1
    assert score.accepted_extras == 1
    assert score.false_positives == 0


def test_clean_case_marks_every_finding_as_false_positive():
    case = Case("clean", extras=[Extra("a.py", 1, 1)], clean=True)
    score = score_run(case, [finding("a.py", 1)])
    assert score.false_positives == 1
    assert score.accepted_extras == 0
    assert score.strict_recall == 1.0


def test_retrieval_metrics_require_relevance_labels():
    unlabelled = score_retrieval([], ["src/a.py"])
    assert unlabelled["precision"] is None
    assert unlabelled["recall"] is None

    scored = score_retrieval(["src/a.py", "src/b.py"], ["src/a.py", "src/c.py"])
    assert scored["precision"] == 0.5
    assert scored["recall"] == 0.5
    assert scored["f1"] == 0.5


def test_chunk_retrieval_metrics_score_ranked_judged_chunks():
    judgments = [
        RetrievalJudgment("a.py", "full_file", 0, True),
        RetrievalJudgment("b.py", "full_file", 0, False),
        RetrievalJudgment("c.py", "full_file", 1, True),
    ]
    chunks = [
        {"file_path": "a.py", "source": "full_file", "chunk_index": 0},
        {"file_path": "b.py", "source": "full_file", "chunk_index": 0},
        {"file_path": "c.py", "source": "full_file", "chunk_index": 1},
    ]

    score = score_retrieval_chunks(judgments, chunks, k=2)

    assert score["precision_at_k"] == 0.5
    assert score["recall_of_judged_relevant_at_k"] == 0.5
    assert score["unjudged_in_top_k"] == 0


def test_chunk_retrieval_precision_is_unavailable_for_unjudged_results():
    score = score_retrieval_chunks(
        [RetrievalJudgment("a.py", "full_file", 0, True)],
        [{"file_path": "b.py", "source": "full_file", "chunk_index": 0}],
        k=1,
    )

    assert score["precision_at_k"] is None
    assert score["unjudged_in_top_k"] == 1
