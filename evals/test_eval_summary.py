import json

from evals.eval_summary import format_retrieval_section, summarize


def test_summarize_uses_case_id_from_current_eval_output():
    report = summarize(
        [
            {
                "case_id": "sample-pr9",
                "runs": 1,
                "per_bug": {
                    "missing-timeout": {"hit_rate": 1.0, "severity": "medium"}
                },
                "always_missed": [],
                "flaky": [],
                "false_positives_per_run": 0.0,
                "strict_recall": 1.0,
                "precision": 1.0,
                "consistency": 1.0,
            }
        ]
    )

    assert "| sample-pr9 | 1 | 1 | 100% | 100% |" in report


def test_retrieval_summary_uses_ascii_placeholders(tmp_path):
    results_file = tmp_path / "retrieval.json"
    results_file.write_text(
        json.dumps(
            {
                "mode": "hybrid",
                "top_k": 8,
                "results": [
                    {
                        "case_id": "unlabeled-case",
                        "pr_number": 8,
                        "label_status": "unlabeled",
                        "latency_ms": 490,
                    }
                ],
                "summary": {
                    "labeled_positive_cases": 0,
                    "macro_average": {
                        "recall": 1.0,
                        "precision": 1.0,
                        "f1": 1.0,
                        "mrr": 1.0,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    section = format_retrieval_section(results_file)

    assert "N/A (unlabeled) | N/A | N/A | N/A | N/A" in section
    assert all(ord(character) < 128 for character in section)
