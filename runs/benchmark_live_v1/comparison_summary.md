# TrustLens Paired Run Summary (`benchmark_live_v1`)

- **Status:** COMPLETE (160/160 completed)
- **Dataset:** `benchmark_v1` (`8a3eed955cb5`)
- **Corpus:** `corpus_v1` (`ef7cb9800613`)
- **Boundary Policy:** `held_out_only` (allowed splits=`['held_out']`, allowed passages=`56`, reserved passages=`32`, reserved retrieved=`0`, active index SHA-256=`31a3019b8f6d`)
- **Budget (Provider Attempts):** `160` this pass / `160` cumulative (cap=`200`, exceeded=`False`)
- **Mode:** `live` | **Pricing version:** `2026-12-deepseek-v1` (all costs are estimates)

## Version Overview (Deterministic Checks Only — Before LLM Judge)

| Metric | Baseline (`v1_baseline`) | Candidate (`v2_candidate`) |
| :--- | :---: | :---: |
| Deterministic Pass | 68/80 (85.0%) | 60/80 (75.0%) |
| Completed / Total | 80/80 | 80/80 |
| Status Counts | `{'completed': 80}` | `{'completed': 80}` |
| Provider Attempts (Retries / Unpriced) | 80 (0 / 0) | 80 (0 / 0) |
| Requested / Observed Model | `['deepseek-chat']` / `['deepseek-flash']` | `['deepseek-chat']` / `['deepseek-flash']` |
| Latency p50 / p95 (ms) | 969.41 / 1512.39 | 1190.85 / 2042.44 |
| Target Tokens (in / out / cached) | 127335 / 9485 / 0 | 50732 / 15318 / 0 |
| Estimated Cost (USD) | $0.049583 | $0.033601 |
| Reason Codes | `{'RETRIEVAL_MISS': 12}` | `{'RETRIEVAL_MISS': 20}` |

## Paired Comparison

- **Completed Pairs:** 80/80
- **Both Pass:** 60
- **Both Fail:** 12
- **Candidate Regressions (Baseline PASS -> Candidate FAIL):** 8
- **Candidate Improvements (Baseline FAIL -> Candidate PASS):** 0
- **Incomplete Pairs (excluded from regressions):** 0

### Candidate Regressions Detected by Deterministic Checks

| Case ID | Topic | Expected | Supporting IDs | Baseline Retrieved | Candidate Retrieved | Candidate Reason Codes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `bench_003` | issues | `answer` | `['p034', 'p050']` | `['p042', 'p034', 'p050', 'p041', 'p064']` | `['p042', 'p034']` | `['RETRIEVAL_MISS']` |
| `bench_005` | issues | `answer` | `['p036', 'p037']` | `['p036', 'p035', 'p037', 'p034', 'p041']` | `['p036', 'p035']` | `['RETRIEVAL_MISS']` |
| `bench_024` | issues | `clarify` | `['p036', 'p037']` | `['p036', 'p045', 'p048', 'p086', 'p037']` | `['p036', 'p045']` | `['RETRIEVAL_MISS']` |
| `bench_025` | issues | `clarify` | `['p034', 'p038']` | `['p038', 'p040', 'p051', 'p034', 'p050']` | `['p038', 'p040']` | `['RETRIEVAL_MISS']` |
| `bench_043` | projects | `answer` | `['p065', 'p075']` | `['p065', 'p070', 'p075', 'p074', 'p085']` | `['p065', 'p070']` | `['RETRIEVAL_MISS']` |
| `bench_044` | projects | `answer` | `['p064', 'p065', 'p073']` | `['p073', 'p064', 'p063', 'p074', 'p065']` | `['p073', 'p064']` | `['RETRIEVAL_MISS']` |
| `bench_054` | projects | `answer` | `['p082', 'p083']` | `['p082', 'p084', 'p083', 'p081', 'p085']` | `['p082', 'p084']` | `['RETRIEVAL_MISS']` |
| `bench_066` | projects | `clarify` | `['p079', 'p080', 'p081']` | `['p039', 'p081', 'p079', 'p080', 'p084']` | `['p039', 'p081']` | `['RETRIEVAL_MISS']` |

