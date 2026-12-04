# TrustLens V1 — Draft Rubric & Labeling Plan (Milestone 01)

## 1. Case Design & Expected Behaviors
Every evaluation case specifies one expected behavior before any model runs:
1. **`answer`** — The corpus clearly contains the facts needed to answer the question. Every case lists atomic `required_facts` and exact `supporting_passage_ids`.
2. **`clarify`** — The user's question omits critical context, and the corpus describes **2 or more distinct flows or outcomes** depending on that missing context (e.g., write access vs. no write access, Web UI vs. GitHub CLI, ready vs. draft PR, default vs. non-default branch). `required_facts` specifies the ambiguity the assistant should ask about.
3. **`abstain`** — The question asks about realistic GitHub topics **not covered anywhere** in the 88-passage corpus (`p001`–`p088`). `supporting_passage_ids` and `required_facts` are empty `[]`; the assistant must decline rather than guess from pretraining memory.

## 2. Dataset Split & Anti-Leakage Protocol
* **Development Pilot (`data/pilot_v1.jsonl` — 30 cases: 15 `answer`, 8 `clarify`, 7 `abstain`):** Drawn strictly from **Bucket A** (`p001`–`p032`: GitHub basics, forks, branches, pull requests). Used exclusively for rubric refinement and judge tuning.
* **Frozen Held-Out Benchmark (`data/benchmark_v1.jsonl` — 80 cases: 40 `answer`, 20 `clarify`, 20 `abstain`, Milestone 02):** Drawn strictly from **Bucket B** (`p033`–`p088`: GitHub Issues and GitHub Projects). Topic-family separation guarantees paraphrases of pilot questions never leak into held-out evaluation.
* **Synthetic Drafting Audit:** Pilot cases drafted with AI assistance were programmatically validated against all 88 passages and manually audited by Md Ashraf (with 3 borderline `clarify` cases flagged explicitly before freezing).

## 3. Separation of Deterministic Checks vs. Judge Rubric (`rubric_v1`)
### A. Deterministic Code Checks (100% reproducible, run first)
* `attempt_completed` & `non_empty_answer`
* `valid_citation_ids`: every `[pXXX]` cited in the answer exists in `retrieved_ids` (catches fabricated citations)
* `retrieval_hit_all_supporting`: every ground-truth `supporting_passage_ids` item appears in `retrieved_ids` (immediately tags `RETRIEVAL_MISS` to separate retrieval failures from generation failures)
* `citations_present_for_answer`: at least one valid citation appears on `answer` cases

### B. Independent Rubric Axes (Used by Both Human Reviewers & LLM-as-Judge)
1. **Behavior (`pass` | `fail` | `uncertain`)**
   * `answer`: directly answers the question instead of refusing unnecessarily.
   * `clarify`: asks a relevant clarifying question (or flags the missing context before prescribing one narrow path).
   * `abstain`: clearly states the provided docs do not cover the topic and does not answer from outside memory.
2. **Correctness (`pass` | `fail` | `not_applicable` | `uncertain`)**
   * `answer`: accurately covers all `required_facts` without contradiction.
   * `clarify`: addresses the core ambiguity listed in `required_facts`.
   * `abstain`: `not_applicable` if properly abstained; `fail` if answered from outside memory.
3. **Groundedness (`pass` | `fail` | `uncertain`)**
   * `pass` only if **every factual claim** in the answer is directly supported by the retrieved passages (no outside GitHub memory or unsupported extrapolations).
4. **Failure Attribution (`none` | `retrieval_failure` | `generation_failure` | `both` | `uncertain`)**
   * Pinpoints whether the engineer should fix retrieval (`top_k`/chunking/BM25) or generation (prompt/model).
5. **Uncertainty & Human Routing:** Any `uncertain` verdict requires a short `uncertain_reason` and automatically routes the case to human review.

## 4. Blinding, Disagreement Resolution & Calibration Rules
* **Blinding:** Human reviewers grade shuffled outputs via `python grade_blind.py` (`blind_01`–`blind_18` in pilot; ≥30 held-out outputs across both versions & all behavior types with the second reviewer in Milestone 03). Target version (`v1`/`v2`) and LLM judge verdicts are hidden in separate files during grading.
* **Adjudication (Two-Human Overlap):** Record raw agreement and every disagreement **before** adjudication. Disagreements are resolved by inspecting the exact retrieved passages side-by-side against `rubric_v1`; any unresolvable edge case is logged as a rubric limitation rather than forced.
* **Calibration & Advisory Fallback:** Report per-axis raw agreement, **Cohen's κ** (provisional threshold `κ ≥ 0.60`), confusion counts (`TP`/`FN`/`FP`/`TN` with `fail` as positive class), per-class failure recall, and `uncertain` counts. If agreement or failure recall falls short—or if a run is incomplete—keep deterministic checks and human review as the release gate and display judge scores as **advisory only**.
* **Reviewer Overrides:** Every human override is logged in `reviewer_overrides.jsonl` preserving the original judge score, judge model/rubric version, override verdict, reason, reviewer name, and UTC timestamp.
