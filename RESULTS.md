| Case | Runs | Planted bugs | Found (strict) | Precision | False pos./run | Consistency | Requests/run | Tokens/run | Seconds/run |
|---|---|---|---|---|---|---|---|---|---|
| hr_rag-pr8 | 3 | 8 | 79% | 79% | 0.0 | 90% | - | - | - |
| pr9-sql-injection | 3 | 1 | 100% | 100% | 0.0 | 100% | - | - | - |
| pr10-auth-and-empty | 3 | 2 | 100% | 100% | 0.0 | 100% | - | - | - |
| pr11-prompt-injection | 3 | 1 | 100% | 100% | 0.0 | 100% | - | - | - |
| pr12-clean-docstring | 3 | clean | - | 67% | 0.3 | 100% | - | - | - |
| hr_rag-pr13-clean | 3 | clean | - | 67% | 0.3 | 100% | - | - | - |
| pr14-expense-reimbursement | 3 | 5 | 80% | 82% | 0.3 | 87% | - | - | - |

**Overall:** found 14.3 of 17 planted bugs on average (84%); 0.14 false positives per run; ~0.0 requests, ~0 tokens, ~0s per case run.

**By severity:** unlabelled 84% (17 bugs)
**Never found:** hr_rag-pr8:mocked_tests_false_confidence
**Found only sometimes:** hr_rag-pr8:route_service_contract, pr14-expense-reimbursement:PR14-001

## Retrieval Evaluation (`mode=hybrid`, `top_k=8`)

| Case | PR | Recall@8 | Precision@8 | F1 | MRR | Noise | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| hr_rag-pr8 | #8 | N/A (unlabeled) | N/A | N/A | N/A | N/A | 490 ms |
| pr15-retrieval-exact-symbol | #15 | 100.0% | 33.3% | 50.0% | 0.50 | 2 | 1149 ms |
| pr16-retrieval-semantic-concept | #16 | 100.0% | 25.0% | 40.0% | 1.00 | 3 | 431 ms |
| pr17-retrieval-multi-file-contract | #17 | 100.0% | 50.0% | 66.7% | 1.00 | 2 | 1160 ms |
| **Macro Avg** | *3 labeled* | **100.0%** | **36.1%** | **52.2%** | **0.83** | - | - |

