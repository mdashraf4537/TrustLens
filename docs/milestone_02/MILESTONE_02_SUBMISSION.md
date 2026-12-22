# TrustLens — Working Prototype & Milestone 02 Technical Review Submission
**Candidate:** Md Ashraf (AI Engineer / Core)  
**Project:** TrustLens (V1: Offline Regression Evaluation for a Document-Grounded FAQ Assistant)  
**Submission Stage:** Milestone 02 / Working Prototype & Expert Review Package (23 December 2026)  
**GitHub Repository:** [https://github.com/mdashraf4537/TrustLens](https://github.com/mdashraf4537/TrustLens)  
**Key Artifacts:** `data/benchmark_v1.jsonl`, `data/benchmark_v1_manifest.json`, `docs/milestone_02/rubric_v2_and_reviewer_guide.md`, `docs/milestone_02/benchmark_v1_audit.md`, `docs/milestone_02/02_benchmark_evaluation_evidence_report.md`, `runs/pilot_live_v2/`, `runs/benchmark_live_v1/`, `runs/pilot_live_v1/review_decisions.jsonl`.

> **Scope & Claims Disclaimer:** This **Evaluation Evidence Report** summarizes offline regression evaluation over a small licensed public corpus (GitHub Docs, CC-BY-4.0) and synthetic test cases. It makes **no claims** of legal compliance, regulatory certification, or production assurance.

---

## Executive Summary — Response to Milestone 01 Checkpoint Review

Every technical, calibration, UX, and operational gap raised in the 5 December 2026 Checkpoint Review has been implemented, tested (`34/34` automated offline tests passing), and demonstrated on both a fresh clean pilot run (`runs/pilot_live_v2`) and the newly frozen **80-case held-out benchmark** (`runs/benchmark_live_v1`):

| Checkpoint Review Deliverable | Status | Concrete Evidence Delivered |
| :--- | :---: | :--- |
| **1. Freeze the evaluation inputs** | **Delivered** | `.gitattributes` LF policy (`raw == lf` SHA-256), `src/trustlens/boundary.py` pre-run enforcement, clean `pilot_live_v2` (`60/60`, **0 reserved passages**), frozen `benchmark_v1.jsonl` (`40 answer / 20 clarify / 20 abstain`, `40 issues / 40 projects`) committed in `887a91a` strictly **before** scoring. |
| **2. Trustworthy paired run under failure** | **Delivered** | Headless 80-case run `benchmark_live_v1` (`160/160` target completed, `0` replay mismatches, `0` reserved passages), attempt-level budget counting retries (`src/trustlens/accounting.py`), `--resume`, incomplete-output exclusion, single-variable ablation (`v2a_depth_only` / `v2b_prompt_only`), and 100% manifest-driven reporting. |
| **3. Independent two-reviewer calibration** | **Delivered** | Pilot-tuned `rubric_v2`, multi-reviewer blind storage (`Md Ashraf` + `Md Taher` = `60` raw rows on **30 held-out outputs**, zero overwrites), raw human-human agreement **before** adjudication, held-out judge κ & failure recall (judge kept **`ADVISORY_ONLY`**), and Md Taher's explicit decision on `pilot_015`. |
| **4. Narrow reviewer demo** | **Delivered** | Single-case CLI (`inspect_case.py`) + zero-dependency local HTML review page (`runs/benchmark_live_v1/review_view.html`, `runs/pilot_live_v1/review_view.html`) showing answers, retrieval ranks, missing passages, full passage text, raw human labels, and append-only decision history. |

---

## 1. Frozen Evaluation Inputs & Enforced Split Boundary

### A. Line-Ending Consistency & Pre-Run Boundary Enforcement
* **Line-ending policy:** Added `.gitattributes` enforcing `LF` (`eol=lf`) across all frozen corpus, dataset, and code files, and updated `scripts/build_corpus.py` to write `newline="\n"`. On disk, `corpus/passages.json` raw SHA-256 now matches its LF SHA-256 and `corpus/corpus_manifest.json` byte-for-byte (`ef7cb9800613c430...`).
* **Split-scoped retrieval (`src/trustlens/retriever.py` & `src/trustlens/boundary.py`):**
  * Pilot runs (`--split pilot` / auto-inferred) index **only** `p001`–`p032` (32 passages).
  * Benchmark runs (`--split held_out` / auto-inferred) index **only** `p033`–`p088` (56 passages).
  * Pre-run validation (`validate_dataset_boundary`) aborts with `BoundaryViolationError` **before any model call** if a case references a reserved topic or passage ID (verified in `tests/test_boundary.py` and `python run_eval.py --validate-only`).
  * Runtime guards also enforce zero reserved passages entering either target or judge inputs (`src/trustlens/judge.py`).

### B. Fresh Clean Pilot Run (`runs/pilot_live_v2`) — Zero Leakage Confirmed
* **Policy:** `pilot_only` (`32` allowed `p001`–`p032`, `56` reserved `p033`–`p088`, **`reserved_passages_retrieved_count = 0`**).
* **Completeness:** Target `60/60` completed (`0` replay mismatches); Judge (`rubric_v2`) `60/60` completed (`59/60` initially + `1` live `--resume` call after raising reasoning `max_tokens` from `2048 → 4096` based on `finish_reason="length"` diagnostics).
* **Deterministic signal:** `v1_baseline` `26/30` vs. `v2_candidate` `22/30` (4 paired retrieval regressions).
* **Verified `rubric_v2` fix on `pilot_015` (small-PR case):** Judge accurately flagged `correctness=fail, groundedness=fail, failure_attribution=both`, explicitly citing missing `p025` and unsupported incremental-benefit claims.

### C. Frozen 80-Case Held-Out Benchmark (`data/benchmark_v1.jsonl`)
* **Composition:** Exactly **80 brand-new cases** (`bench_001`–`bench_080`), balanced **40 `issues`** (`create-issue.md` `p033`–`p046`, `issues-sq.md` `p047`–`p062`) and **40 `projects`** (`create-project.md` `p063`–`p067`, `copy-project.md` `p068`–`p070`, `projects.md` `p071`–`p088`), with **`40 answer`**, **`20 clarify`**, and **`20 abstain`** (`20/10/10` per topic).
* **Four-layer overlap check (`docs/milestone_02/benchmark_v1_audit.md` & `tests/test_benchmark_v1.py`):**
  1. Strict topic & passage disjointness (`held_out_only`, `violation_count = 0`).
  2. Normalized exact-match check across all `2,400` benchmark-vs-pilot pairs and `3,160` internal pairs: **`0` matches**.
  3. Token n-gram Jaccard similarity vs. `pilot_v1.jsonl`: max unigram **`0.2778`** (threshold `< 0.40`), max bigram **`0.0667`** (threshold `< 0.15`).
  4. Manual passage-by-passage audit (documenting identical/overlapping passages `p066`/`p076`, `p064`/`p074`, `p065`/`p075` and verifying all 20 `abstain` questions via BM25 sweep across all 88 passages).
* **Pre-scoring freeze provenance:** Approved by Md Ashraf and frozen in `data/benchmark_v1_manifest.json` (`dataset_lf_sha256 == dataset_raw_sha256 == 8a3eed955cb5...`, `benchmark_runs_present_at_freeze: []`) and committed to Git (`887a91a`, right after Phase A commit `fb7ce62`) **strictly before** running `benchmark_live_v1`.

---

## 2. Trustworthy Paired Run Under Failure & Ablation (`runs/benchmark_live_v1`)

### A. 80-Case Held-Out Paired Run — Attempt-Level Cost, Latency & Operational Summary
*(All counts and commentary computed dynamically from `run_manifest.json` and `judge_manifest.json`; pricing version `2026-12-deepseek-v1`; all USD figures are conservative estimates across priced attempts including retries.)*

| Component | Completed | Provider Attempts (Retries / Unpriced) | Tokens (in / out / cached / reasoning) | Latency p50 / p95 (ms) | Est. Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Target: `v1_baseline` (`top_k=5, prompt_v1_strict`) | 80/80 | 80 (0 / 0) | 127,335 / 9,485 / 0 / 0 | 969.4 / 1,512.4 | \$0.049583 |
| Target: `v2_candidate` (`top_k=2, prompt_v2_compact`) | 80/80 | 80 (0 / 0) | 50,732 / 15,318 / 0 / 0 | 1,190.9 / 2,042.4 | \$0.033601 |
| Judge: `deepseek-reasoner` → `deepseek-flash` (`rubric_v2`) | 159/160 (cache hits: 1) | 162 (3 / 0) | 381,693 / 119,916 / 148,992 / 98,100 | 2,486.0 / 8,085.4 | \$0.214604 |
| **Total Run Estimate** | — | **322 attempts (3 retries / 0 unpriced)** | — | — | **\$0.297788** |

* **Operational trade-off confirmed on held-out topics:** Cutting `top_k` from `5 → 2` reduced input tokens by **-60.2%** (`127,335 → 50,732`), but loosening the prompt raised output tokens by **+61.5%** (`9,485 → 15,318`). Candidate was **slower** (p50 `1,191 ms` vs. `969 ms`), saved only **\$0.016**, and introduced **29 paired regressions**.
* **Deterministic replay & boundary:** `python run_eval.py --replay runs/benchmark_live_v1/records.jsonl` verified **160/160 records, 0 mismatches**; `reserved_passages_retrieved_count = 0`.
* **Root cause of truncated judge responses verified:** `requested_model` (`deepseek-reasoner`) and `observed_model` (`deepseek-flash`) are stored separately alongside `finish_reason` and `reasoning_tokens`. The single incomplete judge record (`bench_054 v2_candidate`) logged `finish_reason="length"` and `reasoning_tokens=4076–4096` across all 3 attempts (`12,268` total reasoning tokens), preserving its attempt usage and routing it to the top of the review queue as `MISSING_JUDGE_OUTPUT`.

### B. Held-Out Quality Summary (`v1_baseline` vs. `v2_candidate`)

| Metric | `v1_baseline` (`top_k=5`, strict) | `v2_candidate` (`top_k=2`, compact) |
| :--- | :---: | :---: |
| Deterministic Pass (`RETRIEVAL_MISS` count) | **68/80** (12) | **60/80** (20) — **8 code regressions** |
| Judge Behavior Pass | **70/80** (87.5%) | **54/79** (68.4%) |
| Judge Correctness Pass / Fail / N/A | **40 / 18 / 20** | **40 / 32 / 6** |
| Judge Groundedness Pass | **79/80** (98.8%) | **52/79** (65.8%) |
| Judge `uncertain` (Routed to Human) | **2** (`bench_002`, `bench_059`) | **2** (`bench_044`, `bench_061`) |
| Paired Regressions Caught (Completed Pairs Only) | — | **29** (`0` incomplete pairs flagged) |

### C. Budget-Cap Failure Handling, `--resume` & Single-Variable Ablation
* **Attempt-level budget & resume (`src/trustlens/accounting.py`, `tests/test_step2_reliability.py`):** Every provider call inside the retry loop decrements `BudgetTracker`. Usage/model metadata is extracted **before** content/JSON validation so failed attempts are never dropped from cost totals. In an offline `3/6` budget-capped trial, the 3 skipped target outputs stay `incomplete`, are **never judged** (`skipped_incomplete_target`), **never trigger regression flags**, and `--resume` completes only the missing 3 records without mutating the prior 3 completed records.
* **Single-variable ablation (`src/trustlens/configs.py`, `src/trustlens/ablation.py`, `run_ablation.py`, `tests/test_step3_ablation.py`):** Added `v2a_depth_only` (`top_k=2`, strict prompt) and `v2b_prompt_only` (`top_k=5`, compact prompt) alongside `v1_baseline` and `v2_candidate`. Offline 4-variant pilot ablation cleanly isolated **3 depth-only breaks** (reporting exact dropped baseline ranks `> 2`) and **1 prompt-only break** with `0` shared breaks.

---

## 3. Independent Two-Reviewer Calibration (`rubric_v2`)

### A. Pilot-Only Rubric Refinement (`docs/milestone_02/rubric_v2_and_reviewer_guide.md`)
Three policy decisions were adjudicated on Milestone 01 pilot disagreements (`pilot_015`–`pilot_018`) **before** scoring `benchmark_v1`:
1. **Clarify rule:** Conditional multi-path answers PASS only when they explicitly name the missing condition(s) and accurately cover the main documented paths (`pilot_017`); flat single-path answers FAIL (`pilot_016`, `pilot_018`).
2. **Passage recall vs. Correctness/Groundedness:** A missing ground-truth passage ID is strictly a retrieval gap; if another retrieved passage supports the fact, correctness and groundedness still PASS.
3. **Strict claim check + `uncertain` routing:** Unsupported causal extrapolations FAIL groundedness (`pilot_015`); borderline partial coverage from a missing passage returns `uncertain` for human review (yielding **4 real `uncertain` verdicts** on `benchmark_live_v1`, up from `0` in Milestone 01).

### B. Raw Human-Human Agreement Before Adjudication (`Md Ashraf` vs. `Md Taher`, Overlap = 30)
Both reviewers independently graded the exact same **30 blinded held-out outputs** (`15 v1_baseline / 15 v2_candidate`; `16 issues / 14 projects`; `16 answer / 8 clarify / 6 abstain`) with target version and judge verdicts hidden and **full retrieved passage text** included. Both reviewers' labels are stored independently by `(blind_id, reviewer)` in `runs/benchmark_live_v1/human_labels.jsonl` (**60 raw rows, zero overwrites**):

| Axis | Overlap | Exact Raw Agreement | Binary Cohen's κ | Raw Disagreements Before Adjudication |
| :--- | :---: | :---: | :---: | :---: |
| Behavior (answer / clarify / abstain) | 30 | **93.3%** (28/30) | **0.842** | 2 |
| Correctness (required facts) | 30 | **63.3%** (19/30; binary 73.1%) | **0.480** | 11 |
| Groundedness (claim support) | 30 | **80.0%** (24/30) | **0.513** | 6 |

*Total outputs with at least one raw human-human axis difference before adjudication:* **`15/30`** (both reviewers' raw labels preserved untouched in `runs/benchmark_live_v1/human_agreement.json`). This highlights genuine rubric-interpretation differences on strictness of partial facts (`correctness`) and paraphrasing (`groundedness`) that we will adjudicate in the Iteration phase.

### C. Held-Out Judge Calibration (`rubric_v2` vs. Blinded Human Labels, N = 30)

| Axis | Human Labeled | Unavail. Judge | Binary N | Excl. (N/A / Unc.) | Raw Agreement | Cohen's κ | Confusion (TP / FN / FP / TN) | Failure Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Behavior | 30 | 1 | 28 | 0 / 1 | **92.9%** | **0.826** | 7 / 2 / 0 / 19 | **77.8%** |
| Correctness | 30 | 1 | 23 | 3 / 3 | **78.3%** | **0.573** *(↑ from 0.395)* | 7 / 0 / 5 / 11 | **100.0%** |
| Groundedness | 30 | 1 | 29 | 0 / 0 | **93.1%** | **0.791** *(↑ from 0.700)* | 5 / 0 / 2 / 22 | **100.0%** |

* **Judge Gate Decision:** **`ADVISORY_ONLY`** — kept advisory because (a) 1 judge call was incomplete (`bench_054`), (b) Correctness `κ = 0.573` is just below the provisional `0.60` threshold, and (c) 2 behavior failures were missed on `bench_022`.
* **Visible Missed Critical Failures (`2`):** `bench_022` (`v1_baseline` `blind_30` and `v2_candidate` `blind_14`, `clarify` on issue template options). Both answers gave conditional multi-path instructions (*"click Get started... if none fits, click Open a blank issue"*), which the `rubric_v2` judge marked `behavior=pass` under Decision 1, whereas the human reviewer marked `behavior=fail` (while agreeing `correctness=pass, groundedness=pass`).
* **Visible Disagreement Example (`bench_001`, `v1_baseline`, `blind_26`):** Judge flagged `correctness=fail` for omitting background framing (*"issues track bugs, enhancements, or other requests"*) even though the user only asked about prerequisites and disabling issues (human marked `pass`).

---

## 4. Narrow Reviewer Demo, Small-PR Handoff & Case Walkthroughs

### A. One Place to Inspect a Case (`inspect_case.py` & `review_view.html`)
* **CLI (`python inspect_case.py --run-dir runs/benchmark_live_v1 --queue / --case-id <id> / --decide ... / --export-html`):** Prioritizes unresolved `MISSING_TARGET_OUTPUT`, `MISSING_JUDGE_OUTPUT`, `DISPUTED_OR_UNCERTAIN`, and `SUBSTANTIVE_REGRESSION` cases at the top so engineers immediately know whether to **rerun a call** or **investigate retrieval/generation/evaluator**.
* **Compact local HTML view:** Zero-dependency `runs/benchmark_live_v1/review_view.html` and `runs/pilot_live_v1/review_view.html` show side-by-side Baseline vs. Candidate answers, retrieval ranks, missing passages highlighted in red, **full passage text**, judge evidence, independent raw labels from both reviewers, and append-only decision history (flagging stale decisions `STALE_DECISION_NEEDS_REVIEW` if a rerun alters outputs).

### B. Walkthrough 1 — Small-PR Disagreement (`pilot_015`) From Full Source Text to Explicit Decision
* **Scenario:** In `runs/pilot_live_v1`, `v2_candidate` dropped `p025` (the passage stating smaller PRs are *faster to review and easier to merge*) and added unsupported claims about giant PRs, yet `rubric_v1` confidently marked `pass`.
* **Teammate Handoff (Observed Trial by `Md Taher`):** Using `runs/pilot_live_v1/review_view.html` and `inspect_case.py`, `Md Taher` located `pilot_015` at the top of the disputed queue, inspected the full text of `p025` vs. `p019`/`p017`, identified the retrieval drop + unsupported claims, and logged an append-only explicit human decision in `runs/pilot_live_v1/review_decisions.jsonl`:
  * `dec_0002` (`2026-12-22T18:34:00Z`, supersedes initial test entry `dec_0001`, preserves full original `rubric_v1` judge snapshot): `decision="override_fail"`, `action_owner="retrieval"`, `reviewer="Md Taher"`, `reason="The candidate misses p025, which explicitly states smaller pull requests are faster to review and easier to merge. It also makes unsupported claims about giant PRs. The primary failure is retrieval because p025 was not retrieved."`

### C. Walkthrough 2 — Held-Out Regression (`bench_003`) & Incomplete Judge Call (`bench_054`)
* **Clear Held-Out Regression (`bench_003`, `issues`, `answer`, caught by `deterministic+judge`):** Baseline retrieved `p034` (rank 2) and `p050` (rank 3) and answered strictly from `p034`. Candidate (`top_k=2`) dropped `p050` (`RETRIEVAL_MISS`) AND fabricated an ungrounded note (*"the repository may have blank issues disabled... a maintainer would need to enable them"*), caught as `groundedness=fail` (`generation_failure`).
* **Incomplete Judge Call (`bench_054`, `projects`, `v2_candidate`):** Surfaced at row 1 of `runs/benchmark_live_v1/review_view.html` as `MISSING_JUDGE_OUTPUT` (`finish_reason="length"`, `reasoning_tokens=4096`) with recommended action to inspect full passages or resume judging—never misclassified as a substantive regression.

---

## 5. Clean-Checkout Verification, Data Privacy & Iteration Roadmap (24 Dec – 6 Jan)

### Reproducibility Commands (Clean Checkout)
```powershell
python -m pytest -v                                                                  # 34/34 offline tests pass
python run_eval.py --dataset data/benchmark_v1.jsonl --split held_out --validate-only # Boundary & LF fingerprint check
python run_eval.py --replay runs/pilot_live_v2/records.jsonl                          # 60/60, 0 mismatches
python run_eval.py --replay runs/benchmark_live_v1/records.jsonl                      # 160/160, 0 mismatches
python inspect_case.py --run-dir runs/benchmark_live_v1 --queue                       # Prioritized review queue
```

### Data Handling & Provider Privacy
* **Outbound live text:** Only public CC-BY-4.0 GitHub Docs passages, synthetic FAQ questions, prompts, and assistant answers leave the workstation to `DEEPSEEK_BASE_URL` (zero outbound traffic in `--dry-run`). Zero customer data, credentials, or PII are ever logged. Local artifacts in `runs/` are inspected only by `Md Ashraf` and `Md Taher` and can be purged by deleting `runs/<run_id>/`.

### Planned Work for Iteration & Documentation (24–30 Dec) → Final Submission (1–6 Jan)
1. **Adjudicate the 15 raw human-human disagreements** on `benchmark_live_v1` with Md Taher (recording explicit `adjudicated` decisions in `review_decisions.jsonl`) and measure diagnosis time vs. a simple scripted baseline.
2. **Three predefined non-security seeded regressions + unchanged control** (removing a required source, breaking citation schema, forcing answers on unsupported questions, plus an unchanged `v1_baseline` control to verify `0` false blocks).
3. **Judge stability re-scoring** on a fixed held-out subset with fresh API calls (reporting verdict flip rate and observed model IDs).
4. **Final polish:** Updated `README.md`, license manifest, short demo walkthrough video, and Final Showcase package.
