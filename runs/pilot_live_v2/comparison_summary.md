# TrustLens Paired Run Summary (`pilot_live_v2`)

- **Status:** COMPLETE (60/60 completed)
- **Dataset:** `pilot_v1` (`31a8231132a2`)
- **Corpus:** `corpus_v1` (`ef7cb9800613`)
- **Boundary Policy:** `pilot_only` (allowed splits=`['pilot']`, allowed passages=`32`, reserved passages=`56`, reserved retrieved=`0`, active index SHA-256=`afa5d41d7a0a`)
- **Budget (Provider Attempts):** `60` this pass / `60` cumulative (cap=`80`, exceeded=`False`)
- **Mode:** `live` | **Pricing version:** `2026-12-deepseek-v1` (all costs are estimates)

## Version Overview (Deterministic Checks Only — Before LLM Judge)

| Metric | Baseline (`v1_baseline`) | Candidate (`v2_candidate`) |
| :--- | :---: | :---: |
| Deterministic Pass | 26/30 (86.7%) | 22/30 (73.3%) |
| Completed / Total | 30/30 | 30/30 |
| Status Counts | `{'completed': 30}` | `{'completed': 30}` |
| Provider Attempts (Retries / Unpriced) | 30 (0 / 0) | 30 (0 / 0) |
| Requested / Observed Model | `['deepseek-chat']` / `['deepseek-flash']` | `['deepseek-chat']` / `['deepseek-flash']` |
| Latency p50 / p95 (ms) | 816.62 / 1412.7 | 1301.1 / 2194.37 |
| Target Tokens (in / out / cached) | 36437 / 3253 / 0 | 14496 / 7103 / 0 |
| Estimated Cost (USD) | $0.014835 | $0.012872 |
| Reason Codes | `{'RETRIEVAL_MISS': 4}` | `{'RETRIEVAL_MISS': 8}` |

## Paired Comparison

- **Completed Pairs:** 30/30
- **Both Pass:** 22
- **Both Fail:** 4
- **Candidate Regressions (Baseline PASS -> Candidate FAIL):** 4
- **Candidate Improvements (Baseline FAIL -> Candidate PASS):** 0
- **Incomplete Pairs (excluded from regressions):** 0

### Candidate Regressions Detected by Deterministic Checks

| Case ID | Topic | Expected | Supporting IDs | Baseline Retrieved | Candidate Retrieved | Candidate Reason Codes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pilot_003` | github_basics | `answer` | `['p002']` | `['p005', 'p014', 'p002', 'p006', 'p021']` | `['p005', 'p014']` | `['RETRIEVAL_MISS']` |
| `pilot_005` | forks | `answer` | `['p007', 'p008']` | `['p008', 'p009', 'p024', 'p007', 'p010']` | `['p008', 'p009']` | `['RETRIEVAL_MISS']` |
| `pilot_015` | pull_requests | `answer` | `['p019', 'p025']` | `['p019', 'p017', 'p025', 'p023', 'p026']` | `['p019', 'p017']` | `['RETRIEVAL_MISS']` |
| `pilot_022` | pull_requests | `clarify` | `['p028']` | `['p020', 'p021', 'p028', 'p031', 'p019']` | `['p020', 'p021']` | `['RETRIEVAL_MISS']` |

