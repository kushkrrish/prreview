| Case | Runs | Planted bugs | Found (strict) | Precision | False pos./run | Consistency | Requests/run | Tokens/run | Seconds/run |
|---|---|---|---|---|---|---|---|---|---|
| holdout-pr18-auth-http-crossfile | 3 | 3 | 100% | 83% | 0.0 | 100% | - | - | - |
| holdout-pr19-leave-accrual | 3 | 3 | 67% | 100% | 0.0 | 78% | - | - | - |
| holdout-pr20-indirect-security | 3 | 2 | 100% | 50% | 2.0 | 100% | - | - | - |
| holdout-pr21-clean | 3 | clean | - | 33% | 0.7 | 100% | - | - | - |

**Overall:** found 7.0 of 8 planted bugs on average (88%); 0.67 false positives per run; ~0.0 requests, ~0 tokens, ~0s per case run.

**By severity:** unlabelled 88% (8 bugs)
**Never found:** none
**Found only sometimes:** holdout-pr19-leave-accrual:PR19-002
