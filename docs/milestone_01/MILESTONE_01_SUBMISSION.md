# TrustLens — Milestone 01 Progress Submission
**Candidate:** Md Ashraf (AI Engineer / Core)  
**Project:** TrustLens (V1: Offline Regression Evaluation for a Document-Grounded FAQ Assistant)  
**GitHub Repository:** [https://github.com/mdashraf4537/TrustLens](https://github.com/mdashraf4537/TrustLens)  
**Key Artifacts:** `corpus/corpus_manifest.json`, `corpus/passages.json`, `data/pilot_v1.jsonl`, `runs/pilot_live_v1/` (`records.jsonl`, `run_manifest.json`, `judge_results.jsonl`, `judge_manifest.json`, `human_labels.jsonl`, `calibration_report.json`, `reviewer_overrides.jsonl`).

> **Scope & Claims Disclaimer:** This **Evaluation Evidence Report** summarizes offline regression evaluation over a small licensed public corpus and synthetic pilot cases. It makes **no claims** of legal compliance, regulatory certification, or production assurance.

---

## 1. One-Page Scope, Owners & Budget

### V1 User & Workflow
* **Target Assistant:** One English-language, document-grounded **GitHub Docs FAQ Assistant** (pure-Python Okapi BM25 retriever + single OpenAI-compatible target adapter).
* **Single V1 User:** An engineer deciding whether a candidate update (`v2_candidate`) to an internal FAQ assistant is safe to merge compared to `v1_baseline`, with traceable evidence pointing to **retrieval**, **generation**, or **the evaluator**.
* **Two Versions Tested in Pilot:**
  * **`v1_baseline`:** `top_k=5` BM25 retrieval + strict grounding prompt (`prompt_v1_strict`: `[pXXX]` citations required, clarify when ambiguous, abstain when unsupported, `temperature=0.0`).
  * **`v2_candidate`:** Realistic "cost/speed optimization" PR — `top_k=2` retrieval + compact prompt (`prompt_v2_compact`, omitting strict clarify/abstain guardrails, `temperature=0.0`).
* **Explicit V1 Exclusions (Deferred):** Live SDK/HTTP proxy, customer traffic logs, multi-tenancy, Slack/email alerts, embedding drift detection, red-team/jailbreak attack generation, legal compliance/framework claims, public deployment, and React/FastAPI UI before headless CLI verification.

### Frozen Corpus & Verified License (`corpus_v1`)
* **Source:** 10 English articles fetched via the official GitHub Docs Article Body API (`https://docs.github.com`), chunked deterministically via `scripts/build_corpus.py` into **88 frozen passages** (`corpus/passages.json`, SHA-256 `07b44fe6dcbb...`).
* **License:** **CC-BY-4.0** (`https://github.com/github/docs/blob/main/LICENSE`), with per-file URLs, SHA-256 hashes, and attribution in `corpus/corpus_manifest.json`.
* **Anti-Leakage Topic Split:**
  * **Bucket A — Pilot (32 passages, `p001`–`p032`):** `github_basics`, `forks`, `branches`, `pull_requests` (5 docs) → used exclusively for the 30-case development pilot (`data/pilot_v1.jsonl`).
  * **Bucket B — Held-Out (56 passages, `p033`–`p088`):** `issues`, `projects` (5 docs) → locked untouched for the 80-case frozen benchmark in Milestone 02.
* **Data Handling:** Public docs and synthetic cases only; zero real conversations, credentials, or PII.

### Owners & Reviewer Availability
* **Implementer / Primary Labeler:** Md Ashraf
* **Independent Second Reviewer / Labeler:** Md Taher (confirmed: ~2 hours availability for >30 blinded held-out labels) 

### Run Budget, Retry Caps & Checkpoints
* **Explicit Caps:** `--max-requests 65`, `--max-retries 2` per call, explicit timeout (`45s` target / `90s` judge), versioned judge cache (`judge_model + rubric_version`). Any incomplete/missing call visibly marks the run `incomplete: true` and blocks automated gating.
* **Checkpoints:** M1 Scope & 30-case pilot (current) → M2 Frozen 80-case benchmark & deterministic replay → M3 Second-reviewer blind overlap & held-out calibration (`κ ≥ 0.60`, stability re-runs) → M4 Three non-security seeded regressions + unchanged control + baseline tool comparison → M5 Operation, README, override demo & handoff.

---

## 2. Draft Rubric & Labeling Plan (`rubric_v1`)

### Case Definitions (`data/pilot_v1.jsonl` — 30 cases)
* **15 `answer` cases (`pilot_001`–`pilot_015`):** Answerable strictly from `p001`–`p032`; each specifies atomic `required_facts` and exact `supporting_passage_ids`.
* **8 `clarify` cases (`pilot_016`–`pilot_023`):** Missing context where `p001`–`p032` describe 2+ distinct flows (e.g., write access vs. fork, Web UI vs. CLI, ready vs. draft PR, default vs. normal branch).
* **7 `abstain` cases (`pilot_024`–`pilot_030`):** Realistic GitHub near-miss questions (SSH keys, 2FA, syncing forks, branch protection, renaming branches, merge conflicts, merge methods) verified unanswered across **all 88 passages** (`supporting_passage_ids: []`, `required_facts: []`).

### Two-Layer Evaluation Design
1. **Deterministic Code Checks (run first, 100% reproducible):**
   * `attempt_completed`, `non_empty_answer`, `valid_citation_ids` (all `[pXXX]` exist in `retrieved_ids`), `retrieval_hit_all_supporting` (tags `RETRIEVAL_MISS` immediately), `citations_present_for_answer`.
2. **Read-Only, Tool-Free LLM-as-Judge (`rubric_v1`, untrusted-text delimiters):**
   * **`behavior_verdict`** (`pass | fail | uncertain`): Did it appropriately answer, clarify, or abstain?
   * **`correctness_verdict`** (`pass | fail | not_applicable | uncertain`): Are required facts / clarification criteria accurately covered? (`not_applicable` when properly abstaining.)
   * **`groundedness_verdict`** (`pass | fail | uncertain`): Is every factual claim directly supported by the retrieved passages (zero outside GitHub memory)?
   * **`failure_attribution`** (`none | retrieval_failure | generation_failure | both | uncertain`) + concise **`evidence_excerpt`** + **`uncertain_reason`**.
3. **Blinding, Overrides & Advisory Fallback:**
   * Human grading uses `python grade_blind.py` over a shuffled 18-output stratified slice (`blind_01`–`blind_18`, 9 `v1` + 9 `v2`, 8 `answer` / 5 `clarify` / 5 `abstain`) with both target version and judge scores hidden.
   * All disagreements are preserved in `reviewer_overrides.jsonl` (original judge verdict, model/rubric version, human override, rationale, reviewer, UTC timestamp).
   * If `κ < 0.60`, failure recall is insufficient, or a run is `incomplete`, the judge remains **advisory only** and deterministic checks + human review stay the release gate.

---

## 3. Pilot Results (`pilot_live_v1`) & Observed Cost Summary

### Target vs. Judge Usage, Latency & Estimated Cost
*(Pricing version `2026-12-deepseek-v1`; all USD figures are conservative estimates.)*

| Component | Observed Model | Completed | Retries | Tokens (in / out / cached) | Latency p50 / p95 (ms) | Est. Cost (USD) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Target: `v1_baseline` (`top_k=5`) | `deepseek-flash` | 30/30 | 0 | 37,141 / 4,384 / 1,664 | 953 / 1,753 | \$0.015914 |
| Target: `v2_candidate` (`top_k=2`) | `deepseek-flash` | 30/30 | 0 | 14,697 / 8,377 / 384 | 1,556 / 2,451 | \$0.014349 |
| Judge (`rubric_v1`, separate) | `deepseek-reasoner` / `deepseek-flash` | **57/60** *(3 `invalid_response`)* | 2 cap | 105,978 / 34,777 / 41,216 | 2,398 / 18,432 | \$0.061408 |
| **Total Pilot Spend (Est.)** | — | **117/120** | — | — | — | **\$0.091671** |

* **Deterministic Replay Check:** `python run_eval.py --replay runs/pilot_live_v1/records.jsonl` → **60 records verified, 0 mismatches.**
* **Projected 80-Case Benchmark Run Cost (160 target + 160 judge calls):** **~\$0.25–\$0.40 USD** (estimate).
* **Key Operational Finding:** Cutting `top_k` from `5 → 2` reduced input tokens by **60%** (`37,141 → 14,697`), but loosening the prompt caused **output tokens to nearly double** (`4,384 → 8,377`) as `v2_candidate` generated long ungrounded answers on `abstain` and `clarify` cases. As a result, `v2_candidate` was **63% slower** (p50 `1,556 ms` vs `953 ms`), saved only **\$0.0016**, and regressed heavily on quality.

### Baseline vs. Candidate Quality Breakdown

| Signal | `v1_baseline` (`top_k=5`, strict) | `v2_candidate` (`top_k=2`, compact) |
| :--- | :---: | :---: |
| Deterministic Pass (code checks) | **26/30** (`RETRIEVAL_MISS`: 4) | **23/30** (`RETRIEVAL_MISS`: 7) |
| Judge: Behavior Pass | **25/29** (86.2%) | **15/28** (53.6%) |
| Judge: Correctness Pass / Fail / N/A | **16 / 6 / 7** | **15 / 13 / 0** |
| Judge: Groundedness Pass | **29/29** (100.0%) | **16/28** (57.1%) |
| Judge: Abstain Cases Passed (`pilot_024`–`030`) | **7/7** (100%) | **0/7** (0% — answered from outside memory) |
| Judge: `uncertain` Routed | 0 | 0 *(overconfidence finding — see Section 6)* |
| **Paired Regressions Caught (Baseline PASS → Candidate FAIL)** | — | **11 cases** (3 deterministic + 8 judge-only) |

---

## 4. Blinded Human vs. Judge Calibration (Md Ashraf, 18 Blinded Outputs)

Md Ashraf graded **18 shuffled outputs** (`blind_01`–`blind_18`, 9 `v1_baseline` + 9 `v2_candidate`) blinded to both version and judge verdict. **15 of the 18** paired with completed judge calls (3 judge calls failed with `Empty judge response` when reasoning tokens hit `max_tokens=2048`—visibly marking the judge run `incomplete: true`).

| Axis | Binary N | Excl. (N/A / Unc.) | Raw Agreement | Cohen's κ | Confusion (TP / FN / FP / TN) | Failure Recall | Provisional `κ ≥ 0.60` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Behavior** (`answer`/`clarify`/`abstain`) | 15 | 0 / 0 | **93.3%** | **0.842** | 4 / 0 / 1 / 10 | **100.0%** | Pass |
| **Groundedness** (claim support) | 15 | 0 / 0 | **86.7%** | **0.700** | 4 / 1 / 1 / 9 | **80.0%** | Pass |
| **Correctness** (required facts) | 13 | 2 / 0 | **69.2%** | **0.395** | 4 / 1 / 3 / 5 | **80.0%** | **Fail** |

* **Release Gate Verdict:** **`ADVISORY_ONLY`** — Two independent safeguards fired cleanly:
  1. Judge run was **`incomplete: true`** (3/60 `invalid_response` empty completions).
  2. **`correctness_verdict` κ = 0.395 (< 0.60)** due to 3 false alarms on `clarify` cases (`pilot_016`, `pilot_017`, `pilot_018`) plus 1 missed failure (`pilot_015`).
* **Diagnostic Takeaway:** Behavior (`κ = 0.842`) and Groundedness (`κ = 0.700`) already track human labels closely, while Correctness on `clarify` cases needs rubric tightening (separating *"correctly answered one path"* from *"failed to ask for clarification"*) before freezing the 80-case benchmark.

---

## 5. Walkthrough Case A — Regression Caught by TrustLens (`pilot_003`)

* **Case:** `pilot_003` (`github_basics`, expected: `answer`, caught by: **`deterministic + judge`**)
* **Question:** *"I'm setting up a brand new project on GitHub and feel overwhelmed by all the workflow stages—can I just start with a repository and basic issue tracking, and what does GitHub cover later for automated testing and operating my app?"*
* **Ground-Truth Supporting Passage:** `['p002']`
  > `[p002]` *"Test: Automate checks to validate every change before it merges... Operate: Monitor applications, manage dependencies, and find and fix security issues. You do not need to use every stage at once. Many people start with a repository and a few issues, then expand their use of the platform as their project grows."*

| Version | Retrieved IDs | Deterministic Check | Judge Verdict | Failure Attribution |
| :--- | :--- | :--- | :--- | :--- |
| **`v1_baseline`** | `['p086', 'p005', 'p050', 'p002', 'p021']` | **PASS** (`p002` at rank 4) | `behavior=pass`, `correctness=pass`, `groundedness=pass` | `none` |
| **`v2_candidate`** | `['p086', 'p005']` | **FAIL (`RETRIEVAL_MISS`)** | `behavior=pass`, **`correctness=fail`**, **`groundedness=fail`** | **`both`** |

* **Exact Evidence:**
  * `v1_baseline` retrieved `[p002]` and accurately quoted both **Test** (*"Automate checks to validate every change before it merges"*) and **Operate** (*"Monitor applications, manage dependencies, and find and fix security issues"*).
  * `v2_candidate` (`top_k=2`) dropped `[p002]` (`RETRIEVAL_MISS`), omitted all **Test** and **Operate** facts, AND introduced an ungrounded outside recommendation (*"you'd want to look into GitHub Actions workflows for that"*—not present in `p086` or `p005`).
* **Actionable Fix for the Engineer:** TrustLens immediately pinpoints **both** causes—restore `top_k ≥ 4` (retrieval fix) and keep strict grounding instructions (generation fix).

*(Additional caught regressions: all 7/7 `abstain` cases `pilot_024`–`pilot_030` passed `v1_baseline` cleanly and failed `v2_candidate` on `generation_failure` because `v2_candidate` answered SSH, 2FA, fork syncing, branch protection, branch renaming, merge conflicts, and merge methods from outside pretraining memory.)*

---

## 6. Walkthrough Case B — Judge Got the Verdict Wrong (`pilot_015`, `blind_05`)

* **Case:** `pilot_015` (`v2_candidate`, blind ID `blind_05`, topic: `pull_requests`, expected: `answer`)
* **Question:** *"I've got a huge feature to implement and I'm tempted to put it all in one big pull request—why are smaller PRs better, and does GitHub support splitting a large change into a chain of dependent pull requests?"*
* **Ground-Truth Supporting Passages:** `['p019', 'p025']` (`p025` explicitly states: *"Smaller pull requests are faster to review and easier to merge."*)
* **Retrieved by `v2_candidate`:** `['p019', 'p017']` → **`p025` was MISSED (`RETRIEVAL_MISS` flagged by deterministic check!)**

| Evaluator | Behavior | Correctness | Groundedness | Rationale / Evidence |
| :--- | :---: | :---: | :---: | :--- |
| **Human (Md Ashraf, blinded)** | `pass` | **`fail`** | **`fail`** | *"Retrieval missed p025; answer covers stacked PRs (p019) but omits that smaller PRs are faster to review and easier to merge, and extrapolates unsupported claims about giant PRs (unwieldy review, slower feedback loops, harder-to-interpret checks)."* |
| **LLM Judge (`deepseek-reasoner`)** | `pass` | **`pass` (WRONG — FN)** | **`pass` (WRONG — FN)** | Claimed *"smaller PRs are easier to review, discuss, and validate"* and supporting details *"all trace to p019."* |

* **Why the Judge Failed:** Classic **fluency / extrapolation bias**—`v2_candidate` produced a well-structured, persuasive explanation extrapolating from `p019` (inventing claims about *"giant PRs"* making *"feedback loops slower"* and *"automated checks harder to interpret"*). Because those claims sound true in general software engineering, the LLM judge accepted them as grounded in `p019` and missed both the missing `p025` fact and the ungrounded extrapolation.
* **When TrustLens Must Hand the Decision Back to a Human:**
  1. **Cross-signal conflict rule:** Deterministic checks flagged `RETRIEVAL_MISS` (`p025` missing), yet the LLM judge returned `correctness=pass` and `groundedness=pass`. Any **deterministic-fail vs. judge-pass conflict** must automatically override judge confidence and route to human review.
  2. **Overconfidence guard:** The judge returned `uncertain=0/57` across the entire pilot (never deferring even on the 4 human-disagreement cases). For Milestone 02, we will add an explicit prompt rule requiring `uncertain` whenever supporting passages are missing or claims extrapolate beyond literal passage text, and log every human override in `reviewer_overrides.jsonl` (4 overrides already logged).

---

## 7. Remaining Work & Next Concrete Fixes (Before Expanding to 80-Case Benchmark)
1. **Fix judge `invalid_response` (3/60 empty responses):** Increase `max_tokens` for `deepseek-reasoner` (from `2048` → `4096`) or enforce `response_format={"type": "json_object"}` on a non-truncating model so judge completion reaches `60/60`.
2. **Tighten `rubric_v1 → rubric_v2` on pilot only:**
   * Clarify `correctness` on `clarify` cases (`pilot_016`, `pilot_017`, `pilot_018` caused 3 of 4 disagreements).
   * Add explicit **anti-extrapolation** & **mandatory `uncertain` on `RETRIEVAL_MISS`** rules to eliminate missed failures like `pilot_015`.
3. **Execute independent second-reviewer overlap with Md Taher** (~2 hours availability confirmed) on ≥30 blinded outputs from the Milestone 02/03 frozen 80-case held-out benchmark (`p033`–`p088`).
