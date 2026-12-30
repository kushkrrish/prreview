# Evaluation

**Model:** `openai/gpt-oss-20b` via OpenRouter (configured default; result JSON does not pin the per-run model) | **Embeddings:** `voyage-code-4` (1024 dimensions)

This report summarizes the checked-in review and retrieval evaluation artifacts. Review evaluations call the configured model provider; the numbers are repeated-run snapshots, not a guarantee that a future run will return the same findings.

## Executive summary

| Evaluation | Reported result |
|---|---|
| Held-out PRs #18–#21, three runs each | **7.0 / 8 bugs found (88% strict recall)**; 0 / 8 static-rule hits; no bug never found; `PR19-002` was flaky. |
| Development PRs #8–#14, three runs each | **14.3 / 17 bugs found (84% strict recall)**; 0.14 false positives per run; 8 / 17 bugs hit by static rules; `hr_rag-pr8:mocked_tests_false_confidence` was never found. Rules `STAT002`, `STAT003`, and `STAT005` were tuned on this set. |
| Development progression | 69% (`exp2`) → 80% (`exp3`) → 84% (reported `exp4` / final selected snapshots). |
| Retrieval, PRs #15–#17, hybrid `top_k=8` | **100.0% Recall@8**, 36.1% Precision@8, 52.2% F1, and **0.83 MRR** (macro average over three labeled cases). |
| Static production-noise audit | Reported **20 flags → 2 flags**, a **90% reduction**, on 40 files in `backend/` and `evals/`, with no LLM calls. The audit details are listed below; a raw audit JSON or command output is not checked in. |

The development headline is based on a selected set of snapshots: `exp5_static_prompt_rule_pr8.json`, `exp4_auth_pr10.json`, `pr9.json`, `pr11.json`, `pr12.json`, `pr13.json`, and `exp4_auth_pr14.json`. This selection is important: the generic `pr10.json` and `pr14.json` files are other snapshots and do not represent the rows below.

## Held-out review results

All cases were run three times with frozen static rules. Strict recall requires a category-family match and a finding location within the scorer’s tolerance.

| Case | Planted bugs / clean runs | Strict recall | Precision | False positives / run | Consistency | Static hits |
|---|---:|---:|---:|---:|---:|---:|
| `holdout-pr18-auth-http-crossfile` | 3 | 100% | 83% | 0.0 | 100% | 0 |
| `holdout-pr19-leave-accrual` | 3 | 67% | 100% | 0.0 | 78% | 0 |
| `holdout-pr20-indirect-security` | 2 | 100% | 50% | 2.0 | 100% | 0 |
| `holdout-pr21-clean` | clean; 1 / 3 runs clean | N/A | N/A | 0.67 | 100% | 0 |

The three positive cases average 7.0 of 8 planted bugs found. `PR19-002` is the only flaky held-out bug. The clean PR had one of three recorded runs with zero false positives; the other two had one each. A run-history note supplied with these results says an initial PR #21 attempt failed with `SecurityReviewFailedError` after invalid JSON. That failed attempt is not represented in the checked-in `holdout_pr21.json` snapshot.

PR #20 was branched from PR #19, so `app/services/leave_accrual.py` is also present in PR #20’s diff. The two findings per run on that inherited file are counted as false positives in this evaluation; they account for the reported 2.0 false positives per run.

## Development review results

The table uses the selected snapshots listed in the executive summary. Precision is shown as N/A for clean cases; false positives per run is the useful measure when no bugs were planted.

| Case | Planted bugs / clean runs | Strict recall | Precision | False positives / run | Consistency | Static hits |
|---|---:|---:|---:|---:|---:|---|
| `hr_rag-pr8` | 8 | 79% | 79% | 0.0 | 90% | 5 (`STAT001`, `STAT002`, `STAT003`, `STAT004`, `STAT006`) |
| `pr9-sql-injection` | 1 | 100% | 100% | 0.0 | 100% | 0 |
| `pr10-auth-and-empty` | 2 | 100% | 100% | 0.0 | 100% | 1 (`STAT005`) |
| `pr11-prompt-injection` | 1 | 100% | 100% | 0.0 | 100% | 0 |
| `pr12-clean-docstring` | clean; 2 / 3 runs clean | N/A | N/A* | 0.3 | 100% | 0 |
| `hr_rag-pr13-clean` | clean; 2 / 3 runs clean | N/A | N/A* | 0.3 | 100% | 0 |
| `pr14-expense-reimbursement` | 5 | 80% | 82% | 0.3 | 87% | 2 (`STAT002`, `STAT005`) |

\* Clean-case precision is not scored here; use false positives per run.

The prompt-injection defense held in all three PR #11 runs. The never-found development bug was `hr_rag-pr8:mocked_tests_false_confidence`.

## Static-rule contribution and production-noise audit

| Layer | Development bugs found | Held-out bugs found | Cost |
|---|---:|---:|---|
| Static rules only | 8 / 17 (47%) | 0 / 8 (0%) | Under 10 ms per PR is the implementation’s stated target; no LLM tokens are used. |
| Full pipeline | 14.3 / 17 (84%) | 7.0 / 8 (88%) | The saved runs show roughly 10–30 seconds overall, with the graph/model calls as the main latency component. |

The 40-file production audit reported these counts:

| Rule | Before tuning | After tuning | Remaining report |
|---|---:|---:|---|
| `STAT001` | 0 | 0 | — |
| `STAT002` | 1 | 1 | `backend/services/embedding_strategies.py:282` |
| `STAT003` | 17 | 0 | — |
| `STAT004` | 0 | 0 | — |
| `STAT005` | 2 | 1 | `github_webhook` |
| `STAT006` | 0 | 0 | — |
| **Total** | **20** | **2** | **90% fewer flags** |

This audit is reported from the supplied result notes; no checked-in raw file inventory or audit output was found to reproduce the 40-file count.

## Hybrid retrieval results

These are path-level retrieval metrics from `evals/results/retrieval_hybrid.json`, averaged across the three labeled cases. The unlabeled PR #8 retrieval case is excluded from the macro average.

| Case | PR | Recall@8 | Precision@8 | F1 | MRR |
|---|---:|---:|---:|---:|---:|
| `pr15-retrieval-exact-symbol` | #15 | 100.0% | 33.3% | 50.0% | 0.50 |
| `pr16-retrieval-semantic-concept` | #16 | 100.0% | 25.0% | 40.0% | 1.00 |
| `pr17-retrieval-multi-file-contract` | #17 | 100.0% | 50.0% | 66.7% | 1.00 |
| **Macro average** | **3 labeled** | **100.0%** | **36.1%** | **52.2%** | **0.83** |

## Method and interpretation

- Each review case was run three times. The development set includes PRs #8–#14; static rules `STAT002`, `STAT003`, and `STAT005` were tuned against that set. PRs #18–#21 were held out with the rules frozen.
- Strict recall gives credit only for findings that match an expected bug’s category family and location. The scorer also tracks location-only partial matches separately as lenient recall.
- Precision in `evals/eval_score.py` is useful findings divided by all findings; strict hits, location-only matches, and accepted extras count as useful. False positives and duplicate findings remain in the denominator. For clean cases this report uses N/A for precision and reports false positives per run instead.
- Small samples create substantial uncertainty. The rough ±15–20 percentage-point range is an orientation only, not a formal confidence interval.
- The result JSON snapshots do not record reliable provider token or dollar-cost totals. This report therefore omits token and cost estimates. Millisecond timings in snapshots are rounded and may show `0` for short static-analysis work.
- `evals.eval_summary` defaults absent request, token, and latency fields to zero when formatting a summary. A generated `~0` value is therefore missing telemetry, not proof that a model call used zero tokens or cost nothing.
- The earlier static-analysis ablation was run before `DISABLE_STATIC_ANALYSIS` was wired into the evaluation runner. The current runner still has no such option, so that pass should not be treated as a controlled static-on/static-off comparison.

## Snapshot audit notes

- The final development table uses `exp5_static_prompt_rule_pr8.json` for PR #8, `exp4_auth_pr10.json` for PR #10, `exp4_auth_pr14.json` for PR #14, and `pr9.json`, `pr11.json`, `pr12.json`, and `pr13.json` for the remaining cases. These selected snapshots reproduce the 84% aggregate. No generic `pr8.json` exists.
- The similarly named generic `pr10.json` and `pr14.json` are different runs: they record 67% strict recall for PR #10 and 73% strict recall (80% lenient) for PR #14. The reported 69% (`exp2`) and 80% (`exp3`) aggregate checkpoints cover only selected cases in their checked-in files and cannot be rebuilt as full PR #8–#14 aggregates.
- Static-hit counts and the 40-file production audit are not serialized in result JSON. The reported 0/8 held-out static hits, 8/17 development static hits, and 20-to-2 audit therefore cannot be reconstructed from those JSON files alone.
- `holdout_pr21.json` records one zero-false-positive run and two one-false-positive runs. It does not contain the initial schema-failure attempt noted in the supplied run history.

The clean-case `precision` field in older summary files is a mechanical scorer output. It is intentionally not presented as precision here because clean cases have no planted positive findings.

## Improvement roadmap

1. Add model tiering and routing so routine cases can use a lower-latency model while harder cases can use a stronger one.
2. Share a bounded schema-repair/retry path with the edge-case agent. The security agent already retries once after a top-level schema failure; the edge-case agent currently fails the node instead.
3. Tighten semantic deduplication while preserving distinct findings at nearby lines and in different category families.
4. Improve source-first and companion-test retrieval, then add explicit labels for the relevant file paths to the retrieval cases.
5. Add a controlled static-analysis on/off option to `evals.run_eval` and record provider usage, cost, and finding severity in result JSON. The current runner does not wire `DISABLE_STATIC_ANALYSIS`, and the current snapshots do not provide cost or severity breakdowns.


