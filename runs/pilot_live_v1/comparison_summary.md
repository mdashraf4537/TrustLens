# TrustLens Paired Run Summary (`pilot_live_v1`)

- **Status:** COMPLETE
- **Dataset:** `pilot_v1` (`799aa4253ef0`)
- **Corpus:** `corpus_v1` (`07b44fe6dcbb`)
- **Mode:** `live` | **Pricing version:** `2026-12-deepseek-v1` (all costs are estimates)

## Version Overview (Deterministic Checks Only — Before LLM Judge)

| Metric | Baseline (`v1_baseline`) | Candidate (`v2_candidate`) |
| :--- | :---: | :---: |
| Deterministic Pass | 26/30 (86.7%) | 23/30 (76.7%) |
| Completed / Total | 30/30 | 30/30 |
| Retries | 0 | 0 |
| Latency p50 / p95 (ms) | 953.48 / 1753.42 | 1556.3 / 2451.01 |
| Target Tokens (in / out) | 37141 / 4384 | 14697 / 8377 |
| Estimated Cost (USD) | $0.015914 | $0.014349 |
| Reason Codes | `{'RETRIEVAL_MISS': 4}` | `{'RETRIEVAL_MISS': 7}` |

## Paired Comparison

- **Both Pass:** 23
- **Both Fail:** 4
- **Candidate Regressions (Baseline PASS -> Candidate FAIL):** 3
- **Candidate Improvements (Baseline FAIL -> Candidate PASS):** 0
- **Incomplete Pairs:** 0

### Candidate Regressions Detected by Deterministic Checks

| Case ID | Topic | Expected | Supporting IDs | Baseline Retrieved | Candidate Retrieved | Candidate Reason Codes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pilot_003` | github_basics | `answer` | `['p002']` | `['p086', 'p005', 'p050', 'p002', 'p021']` | `['p086', 'p005']` | `['RETRIEVAL_MISS']` |
| `pilot_005` | forks | `answer` | `['p007', 'p008']` | `['p008', 'p009', 'p024', 'p007', 'p010']` | `['p008', 'p009']` | `['RETRIEVAL_MISS']` |
| `pilot_015` | pull_requests | `answer` | `['p019', 'p025']` | `['p019', 'p017', 'p025', 'p023', 'p027']` | `['p019', 'p017']` | `['RETRIEVAL_MISS']` |

