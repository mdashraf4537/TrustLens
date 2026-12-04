# TrustLens — Pilot Evaluation Evidence Report (Milestone 01)

> **Disclaimer:** This report summarizes offline evaluation evidence on a small public corpus and synthetic pilot cases. It makes **no claims** of legal compliance, regulatory certification, or production assurance.

## 1. Run Metadata & Scope

- **Run ID:** `pilot_live_v1` (created `2026-12-04T18:43:12.655526+00:00`)
- **Dataset:** `pilot_v1` (30 pilot cases: 15 `answer`, 8 `clarify`, 7 `abstain`; SHA-256 `799aa4253ef0`)
- **Corpus:** `corpus_v1` (10 frozen GitHub Docs CC-BY-4.0 articles → 88 passages; SHA-256 `07b44fe6dcbb`)
- **Target Model Observed:** `deepseek-flash`
- **Judge Model Observed:** `deepseek-flash, deepseek-reasoner` (`rubric_v1`)
- **Run Completeness:** Target `COMPLETE (60/60)` | Judge `INCOMPLETE`
- **Judge Gate Status:** `ADVISORY_ONLY` — Incomplete run detected; human review required before any release gate.

## 2. Target vs. Judge Cost, Latency & Operational Summary

*(Pricing version: `2026-12-deepseek-v1`. All USD figures are conservative estimates.)*

| Component | Completed | Retries | Tokens (in / out / cached) | Latency p50 / p95 (ms) | Est. Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Target: `v1_baseline` (`top_k=5`, strict) | 30/30 | 0 | 37141 / 4384 / 1664 | 953.48 / 1753.42 | \$0.015914 |
| Target: `v2_candidate` (`top_k=2`, compact) | 30/30 | 0 | 14697 / 8377 / 384 | 1556.3 / 2451.01 | \$0.014349 |
| Judge: `deepseek-flash, deepseek-reasoner` (`rubric_v1`) | 57/60 (cache hits: 0) | - | 105978 / 34777 / 41216 | 2397.8 / 18431.73 | \$0.061408 |

**Key Operational Finding:** Cutting `top_k` from `5 → 2` reduced input tokens by ~60% (`37,141 → 14,697`), but loosening the prompt caused output tokens to nearly double (`4,384 → 8,377`). Because output tokens dominate latency and cost, `v2_candidate` was actually **slower** (p50 `1556 ms` vs `953 ms`), saved only ~\$0.0016, and introduced measurable quality regressions.

## 3. Baseline vs. Candidate Quality Summary

- **Deterministic Checks:** `v1_baseline` passed **26/30** (`RETRIEVAL_MISS`: 4) vs. `v2_candidate` **23/30** (`RETRIEVAL_MISS`: 7).
- **Paired Regressions Caught (Baseline PASS → Candidate FAIL):** **11** cases.

| LLM-as-Judge Axis | `v1_baseline` | `v2_candidate` |
| :--- | :---: | :---: |
| Behavior Pass | 25/29 | 15/28 |
| Correctness Pass / Fail / N/A | 16 / 6 / 7 | 15 / 13 / 0 |
| Groundedness Pass | 29/29 | 16/28 |
| Uncertain (Routed to Human) | 0 | 0 |
| Failure Attributions | `{'both': 0, 'generation_failure': 5, 'none': 22, 'retrieval_failure': 2, 'uncertain': 0}` | `{'both': 3, 'generation_failure': 12, 'none': 13, 'retrieval_failure': 0, 'uncertain': 0}` |

## 4. Judge Calibration vs. Blinded Human Labels

Evaluated on **18 blinded outputs** (shuffled across `v1_baseline` and `v2_candidate`, with version and judge verdicts hidden during human grading).

| Axis | Binary N | Excl. (N/A / Unc.) | Raw Agreement | Cohen's κ | Confusion (TP / FN / FP / TN) | Failure Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Behavior (answer / clarify / abstain) | 15 | 0 / 0 | 93.3% | 0.842 | 4 / 0 / 1 / 10 | 100.0% |
| Correctness (required facts) | 13 | 2 / 0 | 69.2% | 0.395 | 4 / 1 / 3 / 5 | 80.0% |
| Groundedness (claim support) | 15 | 0 / 0 | 86.7% | 0.700 | 4 / 1 / 1 / 9 | 80.0% |

**Decision:** `ADVISORY_ONLY` — Incomplete run detected; human review required before any release gate.

## 5. Walkthrough Case A — Regression Caught by TrustLens

- **Case:** `pilot_003` (`github_basics`, expected: `answer`, caught by: `deterministic+judge`)
- **Question:** I'm setting up a brand new project on GitHub and feel overwhelmed by all the workflow stages—can I just start with a repository and basic issue tracking, and what does GitHub cover later for automated testing and operating my app?
- **Ground-Truth Supporting Passages:** `['p002']`
- **Baseline (`v1_baseline`) Retrieved:** `['p086', 'p005', 'p050', 'p002', 'p021']` | Det Pass: `True` | Judge: `{'behavior_verdict': 'pass', 'correctness_verdict': 'pass', 'groundedness_verdict': 'pass', 'failure_attribution': 'none', 'evidence_excerpt': 'The answer directly states that users can start with a repository and issues and expand later, and it accurately covers Test as automating checks before merge and Operate as monitoring applications, managing dependencies, and finding/fixing security issues, all supported by [p002].', 'uncertain_flag': False, 'uncertain_reason': ''}`
- **Candidate (`v2_candidate`) Retrieved:** `['p086', 'p005']` | Det Pass: `False` (`['RETRIEVAL_MISS']`) | Judge: `{'behavior_verdict': 'pass', 'correctness_verdict': 'fail', 'groundedness_verdict': 'fail', 'failure_attribution': 'both', 'evidence_excerpt': 'The answer fails to cover the required Test and Operate facts, saying that "for automated testing specifically ... the passages here don\'t detail it—you\'d want to look into GitHub Actions workflows" and never mentions monitoring applications, managing dependencies, or finding/fixing security issues. The required supporting passage p002 was missing from retrieval, and the answer also introduces an outside reference to GitHub Actions workflows not supported by the retrieved passages.', 'uncertain_flag': False, 'uncertain_reason': ''}`

**Supporting Passage Excerpt:**
> `[p002]` [What is GitHub? > GitHub and the software development life cycle] The software development life cycle describes the stages a software project moves through, from the first idea to running code in production. GitHub is designed to support every stage of that process. | Stage | What you can do on Git...

**Baseline Answer Excerpt:** Yes—you can absolutely start small. GitHub's own documentation says you don't need to use every stage at once: "Many people start with a repository and a few issues, then expand their use of the platform as their project grows" [p002]. **Starting with a repository and basic issue tracking** - Creating a repository to s...

**Candidate Answer Excerpt:** Yes—you can absolutely start small. You don't need to adopt every workflow stage at once. **Start with the basics: a repository + issues** The official "Start your journey" tutorials are designed exactly for this. They walk you through building a small website step by step, and you don't need to know Git beforehand. Ea...

## 6. Walkthrough Case B — Human Reviewer vs. LLM Judge Disagreement

- **Case:** `pilot_018` (`v1_baseline`, blind ID `blind_02`, expected: `clarify`)
- **Question:** I need to create a new branch directly on GitHub's website for some upcoming work—what steps should I follow?
- **Disagreement Axes:** `[{'axis': 'correctness_verdict', 'human': 'pass', 'judge': 'fail'}]`
- **Human Verdict (Md Ashraf):** `behavior=fail`, `correctness=pass`, `groundedness=pass` — Note: _(none)_
- **Judge Verdict:** `behavior=fail`, `correctness=fail`, `groundedness=pass` — Evidence: _The answer prescribes a single path: “You can create a branch directly on the GitHub website using the branch dropdown menu,” and only notes fork/write access; it does not ask whether the user has write access, is creating a branch for an issue, or prefers the branches overview versus the branch dropdown. p014 supports the dropdown steps, but p013 (branches overview entrypoint) is missing from retrieved_ids._
- **Assistant Answer Excerpt:** You can create a branch directly on the GitHub website using the branch dropdown menu: 1. On GitHub, navigate to the main page of the repository [p014]. 2. Select the branch dropdown menu, in the file tree view or at the top of the integrated file editor [p014]. 3. Optionally, to create the new branch from a branch other than the default ...
- **Human-Handoff Rule:** Whenever a case hits `uncertain`, shows a retrieval miss alongside a confident answer, or disagrees with deterministic checks, TrustLens routes it to the human review queue and logs the override (preserving original judge verdict, reviewer, reason, and timestamp in `reviewer_overrides.jsonl`).

## 7. Known Limitations & Remaining Work

- This is the **30-case development pilot** (`pilot_v1`). Judge tuning happens on this pilot only.
- The **80-case frozen held-out benchmark** (from locked `p033`–`p088` Issues & Projects passages) and **independent second reviewer blind overlap (≥30 outputs)** are scheduled for the next milestone.
- Stability testing (fresh repeat judge calls) and seeded regression suite (3 predefined non-security regressions + unchanged control) will run against the frozen 80-case benchmark.
