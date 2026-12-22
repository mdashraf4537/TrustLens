# TrustLens — Evaluation Evidence Report (`benchmark_v1`)

> **Disclaimer:** This report summarizes offline evaluation evidence on a small licensed public corpus and synthetic test cases. It makes **no claims** of legal compliance, regulatory certification, or production assurance.

## 1. Run Metadata & Scope

- **Run ID:** `benchmark_live_v1` (created `2026-12-14T08:39:07.859403+00:00`)
- **Dataset:** `benchmark_v1` (80 cases: 20 `abstain`, 40 `answer`, 20 `clarify`; SHA-256 `8a3eed955cb5`)
- **Corpus & Boundary:** `corpus_v1` (policy `held_out_only`, `56` allowed / `32` reserved passages, reserved retrieved=`0`, active index SHA-256 `31a3019b8f6d`; SHA-256 `ef7cb9800613`)
- **Target Models (Requested → Observed):** `deepseek-chat` → `deepseek-flash`
- **Judge Models (Requested → Observed):** `deepseek-reasoner` → `deepseek-flash` (`rubric_v2`)
- **Run Completeness:** Target `COMPLETE (160/160)` | Judge `INCOMPLETE (159/160; eligible=160, skipped_incomplete_target=0)`
- **Judge Gate Status:** `ADVISORY_ONLY` — Incomplete run detected; human review required before any release gate.

## 2. Target vs. Judge Cost, Latency & Operational Summary

*(Pricing version: `2026-12-deepseek-v1`. All USD figures are conservative estimates aggregated across all priced provider attempts, including retries.)*

| Component | Completed | Provider Attempts (Retries / Unpriced) | Tokens (in / out / cached / reasoning) | Latency p50 / p95 (ms) | Est. Cost (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Target: `v1_baseline` (`top_k=5, prompt_v1_strict`) | 80/80 | 80 (0 / 0) | 127335 / 9485 / 0 / 0 | 969.41 / 1512.39 | \$0.049583 |
| Target: `v2_candidate` (`top_k=2, prompt_v2_compact`) | 80/80 | 80 (0 / 0) | 50732 / 15318 / 0 / 0 | 1190.85 / 2042.44 | \$0.033601 |
| Judge: `deepseek-reasoner` → `deepseek-flash` (`rubric_v2`) | 159/160 (cache hits: 1) | 162 (3 / 0) | 381693 / 119916 / 148992 / 98100 | 2486.03 / 8085.39 | \$0.214604 |

**Operational Summary (Computed from Current Run):** Comparing `v1_baseline` to `v2_candidate`, input tokens changed from `127,335` to `50,732` (-60.2%), output tokens changed from `9,485` to `15,318` (+61.5%), and median latency was `969.41 ms` (`v1_baseline`) vs `1190.85 ms` (`v2_candidate`). Total estimated spend across priced target and judge attempts is **\$0.297788 USD** (unpriced provider attempts: `0`). Completed paired regressions flagged: **29**; incomplete pairs excluded from regression flags: **0**.

## 3. Baseline vs. Candidate Quality Summary

- **Deterministic Checks:** `v1_baseline` passed **68/80** (`{'RETRIEVAL_MISS': 12}`) vs. `v2_candidate` **60/80** (`{'RETRIEVAL_MISS': 20}`).
- **Paired Regressions Caught (Completed Pairs Only — Baseline PASS → Candidate FAIL):** **29** cases.
- **Incomplete Pairs (Excluded from Regressions — Require Resume/Review):** **0** cases.

| LLM-as-Judge Axis | `v1_baseline` | `v2_candidate` |
| :--- | :---: | :---: |
| Behavior Pass | 70/80 | 54/79 |
| Correctness Pass / Fail / N/A | 40 / 18 / 20 | 40 / 32 / 6 |
| Groundedness Pass | 79/80 | 52/79 |
| Uncertain (Routed to Human) | 2 | 2 |
| Failure Attributions | `{'both': 1, 'generation_failure': 10, 'none': 60, 'retrieval_failure': 7, 'uncertain': 2}` | `{'both': 7, 'generation_failure': 25, 'none': 40, 'retrieval_failure': 7, 'uncertain': 0}` |

## 4. Judge Calibration vs. Blinded Human Labels

Evaluated on **30 blinded outputs** (eligible with usable judge verdicts: **29**, unavailable/invalid judge verdicts: **1**).

| Axis | Human Labeled | Unavail. Judge | Binary N | Excl. (N/A / Unc.) | Raw Agreement | Cohen's κ | Confusion (TP / FN / FP / TN) | Failure Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Behavior (answer / clarify / abstain) | 30 | 1 | 28 | 0 / 1 | 92.9% | 0.826 | 7 / 2 / 0 / 19 | 77.8% |
| Correctness (required facts) | 30 | 1 | 23 | 3 / 3 | 78.3% | 0.573 | 7 / 0 / 5 / 11 | 100.0% |
| Groundedness (claim support) | 30 | 1 | 29 | 0 / 0 | 93.1% | 0.791 | 5 / 0 / 2 / 22 | 100.0% |

**Missed Critical Failures (Human FAIL, Judge PASS):** `2`
- `bench_022` (`v1_baseline`, blind `blind_30`): missed axes `['behavior_verdict']`
- `bench_022` (`v2_candidate`, blind `blind_14`): missed axes `['behavior_verdict']`

**Decision:** `ADVISORY_ONLY` — Incomplete run detected; human review required before any release gate.

### Raw Human-Human Agreement Before Adjudication (`Md Ashraf` vs. `Md Taher`, overlap = `30`)

| Axis | Overlap | Exact Raw Agreement | Binary κ |
| :--- | :---: | :---: | :---: |
| Behavior (answer / clarify / abstain) | 30 | 93.3% | 0.842 |
| Correctness (required facts) | 30 | 63.3% | 0.480 |
| Groundedness (claim support) | 30 | 80.0% | 0.513 |

Human-human raw disagreements before adjudication: `15` (both reviewers' raw labels preserved independently).

## 5. Walkthrough Case A — Regression Caught by TrustLens

- **Case:** `bench_003` (`issues`, expected: `answer`, caught by: `deterministic+judge`)
- **Question:** My repository has issue templates set up, but I want to report something that doesn't fit any of them—how do I open a blank issue from the repo's Issues tab?
- **Ground-Truth Supporting Passages:** `['p034', 'p050']`
- **Baseline (`v1_baseline`) Retrieved:** `['p042', 'p034', 'p050', 'p041', 'p064']` | Det Pass: `True` | Judge: `{'behavior_verdict': 'pass', 'correctness_verdict': 'pass', 'groundedness_verdict': 'pass', 'failure_attribution': 'none', 'evidence_excerpt': "Assistant states to navigate to repository main page, click Issues under repository name, click New issue, and if templates are used, click Open a blank issue when the desired type isn't in the available options—all explicitly supported by retrieved passage p034.", 'uncertain_flag': False, 'uncertain_reason': ''}`
- **Candidate (`v2_candidate`) Retrieved:** `['p042', 'p034']` | Det Pass: `False` (`['RETRIEVAL_MISS']`) | Judge: `{'behavior_verdict': 'pass', 'correctness_verdict': 'pass', 'groundedness_verdict': 'fail', 'failure_attribution': 'generation_failure', 'evidence_excerpt': 'The answer accurately gives the required steps from [p034], including clicking "Open a blank issue" when templates don\'t fit. However, the extra note—"If you don\'t see Open a blank issue, the repository may have blank issues disabled... a maintainer would need to enable them"—is not supported by any retrieved passage.', 'uncertain_flag': False, 'uncertain_reason': ''}`

**Supporting Passage Excerpt:**
> `[p034]` [Creating an issue > Creating an issue from a repository] 1. On GitHub, navigate to the main page of the repository. 2. Under your repository name, click **[issue-opened] Issues**. 3. Click **New issue**. 4. If your repository uses issue templates, next to the type of issue you'd like to open, click...
> `[p050]` [Quickstart for GitHub Issues > Opening a blank issue] First, create an issue. There are multiple ways to create an issue; you can choose the most convenient method for your workflow. This example will use the GitHub UI. For more information about other ways to create an issue, see [Creating an issu...

**Baseline Answer Excerpt:** On GitHub, navigate to the main page of the repository, then under your repository name, click **Issues** [p034]. Click **New issue** [p034]. If your repository uses issue templates, click **Open a blank issue** when the type of issue you'd like to open isn't included in the available options [p034]. Then enter a title...

**Candidate Answer Excerpt:** To open a blank issue when your repo has templates: 1. Go to your repository's main page and click **Issues** under the repo name. 2. Click **New issue**. 3. On the template chooser, since none of the templates fit, click **Open a blank issue** (shown below the available template options) [p034]. 4. Fill in the **Title...

## 6. Walkthrough Case B — Human Reviewer vs. LLM Judge Disagreement

- **Case:** `bench_001` (`v1_baseline`, blind ID `blind_26`, expected: `answer`)
- **Question:** Before I start tracking bugs in a repository on GitHub, what permissions or repository conditions do I need, and can Issues be turned off for a repo?
- **Disagreement Axes:** `[{'axis': 'correctness_verdict', 'human': 'pass', 'judge': 'fail'}]`
- **Human Verdict (Md Ashraf):** `behavior=pass`, `correctness=pass`, `groundedness=pass` — Note: _(none)_
- **Judge Verdict:** `behavior=pass`, `correctness=fail`, `groundedness=pass` — Evidence: _The answer correctly states the repository/write-access and issues-enabled prerequisites and that administrators can disable issues, but omits the required fact that issues can be used to track bugs, enhancements, or other requests [p033]._
- **Assistant Answer Excerpt:** To create an issue, you need a repository that you have write access to (or you can create a new repository), and the repository must have issues enabled [p049]. Repository administrators can disable issues for a repository [p033].
- **Human-Handoff Rule:** Any incomplete run, `uncertain` verdict, retrieval miss paired with a confident answer, or deterministic/judge disagreement routes to human review with original verdicts preserved.

## 7. Data Handling, Provider Privacy & Limitations

- **What leaves the workstation (live runs only):** Synthetic FAQ questions, public CC-BY-4.0 GitHub Docs passages retrieved for each case, system prompts, and assistant answers sent to the configured OpenAI-compatible API endpoint (`DEEPSEEK_BASE_URL`, default `https://api.deepseek.com`). In `--dry-run` mode, **zero** data leaves the local machine.
- **Excluded data:** Zero real customer conversations, credentials, API keys, or PII enter evaluation inputs or provider logs.
- **Local storage & access:** Run artifacts (`runs/<run_id>/`) are stored locally on the engineer's workstation and inspected only by the implementer (`Md Ashraf`) and confirmed second reviewer (`Md Taher`, via blinded exports).
- **Provider retention:** Subject to the configured API provider's API Terms & Privacy Policy (DeepSeek API); because all inputs are public CC-BY-4.0 docs and synthetic questions, no private or regulated data is exposed. Delete local `runs/<run_id>/` folders to purge evaluation records.
