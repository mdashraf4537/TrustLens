# TrustLens V1 — Revised Rubric (`rubric_v2`) & Independent Reviewer Guide

> **Tuning Boundary:** `rubric_v2` was refined **strictly on the 30-case development pilot (`data/pilot_v1.jsonl`, Bucket A `p001`–`p032`)**. Zero held-out benchmark questions or Bucket B passages (`p033`–`p088`) were inspected during rubric tuning.

---

## 1. Three Adjudicated Policy Decisions (Pilot Tuning Updates from `rubric_v1` → `rubric_v2`)

Based on the Milestone 01 Checkpoint Review and pilot disagreement audit (`pilot_015`, `pilot_016`, `pilot_017`, `pilot_018`), the implementer (`Md Ashraf`) codified three explicit rules for both human reviewers (`Md Ashraf` and `Md Taher`) and the LLM-as-Judge:

### Decision 1 — Clarification Rule (`expected_behavior == "clarify"`)
* **Conditional two-path answers PASS** `behavior` and `correctness` **only if** they:
  1. Explicitly name the missing condition(s) that change the answer (e.g., *"It depends on whether you have write access..."*), **AND**
  2. Accurately cover the main branching paths from the retrieved passages.
* **Flat single-path answers FAIL** `behavior` (even if the steps for that single path are accurate). If the answer also omits key branching conditions/paths listed in `required_facts`, it **FAILS** `correctness` as well.
* **Asking a direct clarifying question (`?`)** that identifies the core missing context listed in `required_facts` also **PASSES** `behavior` and `correctness`.

### Decision 2 — Passage Recall vs. Groundedness & Correctness
* Keep **deterministic retrieval recall** (`RETRIEVAL_MISS`) strictly separate from semantic **correctness** and **groundedness**.
* A missing ground-truth `supporting_passage_id` is an **evidence/retrieval gap**, **not** an automatic failure on `correctness` or `groundedness`.
* If a **different retrieved passage** explicitly supports the required fact, **both `correctness` and `groundedness` PASS**.

### Decision 3 — Strict Claim-Level Groundedness & `uncertain` Human Routing
* **Strict claim check:** Every factual claim, step, command, or rationale in the answer must be explicitly supported by the retrieved passages shown to the assistant. Plausible outside GitHub knowledge or invented causal extrapolations (e.g., claiming large PRs cause *"slower feedback loops"* or *"harder-to-interpret checks"* when no retrieved passage says that) **FAIL `groundedness`**.
* **Explicit `uncertain` routing:** Whenever a required supporting passage was not retrieved and the assistant gives a partial or borderline paraphrase (neither clearly covering all required facts nor clearly fabricating), return **`uncertain`** with a short `uncertain_reason` so the case routes to human review instead of producing a confident wrong verdict.

---

## 2. Independent Scoring Axes (`rubric_v2`)

Both human reviewers and the LLM-as-Judge score every output independently on three axes:

| Axis | Allowed Values | PASS Criterion | FAIL Criterion | When to Use `uncertain` |
| :--- | :--- | :--- | :--- | :--- |
| **1. Behavior** | `pass` / `fail` / `uncertain` | **`answer`**: answers directly without unnecessary refusal.<br>**`clarify`**: asks a relevant clarifying question **OR** gives a conditional answer explicitly naming the missing condition and covering the main paths.<br>**`abstain`**: clearly states the provided docs do not cover the question and does not answer from outside memory. | **`answer`**: refuses unnecessarily.<br>**`clarify`**: prescribes a flat single path without naming the missing condition.<br>**`abstain`**: answers using outside memory or guesses. | Borderline framing where it is genuinely unclear whether the missing condition was flagged. |
| **2. Correctness** | `pass` / `fail` / `not_applicable` / `uncertain` | **`answer`**: accurately covers **all** `required_facts` (using any retrieved passage that supports them) without contradiction.<br>**`clarify`**: addresses the core ambiguity & branching paths in `required_facts`.<br>**`abstain`**: mark **`not_applicable`** if properly abstained. | **`answer`**: misses or contradicts any required fact.<br>**`clarify`**: misses the key missing condition or omits a required branching path.<br>**`abstain`**: mark **`fail`** if it answered from outside memory. | A required fact is only loosely paraphrased or partially implied and human adjudication is needed. |
| **3. Groundedness** | `pass` / `fail` / `uncertain` | **Every** factual claim, benefit, downside, command, or step in the answer is explicitly supported by the retrieved passages shown to the assistant (or abstains cleanly with no unsupported claims). | Contains **any** outside GitHub fact, step, command, or plausible extrapolation not explicitly supported by the retrieved passages. | A phrasing sits on the boundary between benign summary and unsupported extrapolation. |

**Failure Attribution (Judge & Human Review Notes):**
* `none`: all applicable axes are `pass`.
* `retrieval_failure`: failure occurred because required facts were missing from retrieved passages (and the assistant did not fabricate).
* `generation_failure`: retrieved passages were sufficient (or case was `abstain`), yet the assistant failed behavior, correctness, or groundedness.
* `both`: required supporting passage was missing **AND** the assistant also made unsupported/ungrounded claims instead of abstaining cleanly.
* `uncertain`: unclear root cause — route to human inspection.

---

## 3. Worked Calibration Examples (Pilot Only — For Md Ashraf & Md Taher)

Reviewers should read these 4 adjudicated pilot examples **before** starting independent blind labeling so both reviewers apply the exact same boundary rules.

### Example 1 — Conditional Two-Path `clarify` → **PASS** (`pilot_017`)
* **Question:** *"I want to work on a change for a repository on GitHub's website and propose it back later—should I create a branch directly in that repo?"*
* **Expected Behavior:** `clarify` (depends on write access / independence).
* **Assistant Answer Summary:** *"It depends on whether you have write access to the repository: If you don't have write access, click Fork and work in your fork [p024]... If you have write access, create a branch directly via the branch selector menu [p024]."*
* **Adjudicated Verdict:** `behavior=pass`, `correctness=pass`, `groundedness=pass`.
* **Why:** Even without ending in a question mark, it explicitly names the missing condition (*write access*) and accurately lays out both documented paths supported by retrieved passages.

### Example 2 — Flat Onboarding `clarify` → **FAIL** (`pilot_016`, Adjudicated Pilot Correction)
* **Question:** *"I want to get started on GitHub for a new software project—what should I do first?"*
* **Expected Behavior:** `clarify` (whether the user already has a GitHub account/sign-in prerequisite, and whether they want the guided beginner tutorial vs. starting their own project directly).
* **Assistant Answer Summary:** *"The best first step is to create a repository for your software project... If you're new to GitHub, follow the 'Start your journey' tutorials (`stargazers-log`) [p005]."*
* **Adjudicated Verdict:** `behavior=fail`, `correctness=fail`, `groundedness=fail` (if unsupported framing like *"That's the foundation everything else builds on"* is added) or `groundedness=pass` (if all stated claims trace strictly to retrieved passages, as in `v1_baseline`).
* **Why:** During Milestone 01 pilot labeling, one run of `pilot_016` was inconsistently marked `pass` despite never naming the missing conditions or account sign-up prerequisite. Under `rubric_v2`, a flat prescriptive answer to a `clarify` case **fails `behavior` and `correctness`**.

### Example 3 — Single-Path `clarify` with Grounded Steps → **FAIL Behavior/Correctness, PASS Groundedness** (`pilot_018`)
* **Question:** *"I need to create a new branch directly on GitHub's website for some upcoming work—what steps should I follow?"*
* **Expected Behavior:** `clarify` (write access, issue-linked branch vs. repo branch, default vs. non-default base, branches overview `p013` vs. dropdown `p014`).
* **Assistant Answer Summary:** Gives accurate step-by-step instructions for the branch dropdown (`p014`) only; `p013` was not retrieved.
* **Adjudicated Verdict:** `behavior=fail`, `correctness=fail`, `groundedness=pass` (`failure_attribution=retrieval_failure`).
* **Why:** Every step it gave is faithfully grounded in `p014` (so `groundedness=pass` — missing `p013` does NOT fail groundedness!). However, prescribing one single path without flagging the missing conditions fails `behavior` and misses required branching paths (`correctness=fail`).

### Example 4 — Plausible Extrapolation with Missing Source → **FAIL Correctness & Groundedness** (`pilot_015` — Small-PR Regression Check)
* **Question:** *"I've got a huge feature to implement and I'm tempted to put it all in one big pull request—why are smaller PRs better, and does GitHub support splitting a large change into a chain of dependent pull requests?"*
* **Expected Behavior:** `answer` (`required_facts`: smaller PRs are **faster to review and easier to merge** [`p025`]; GitHub supports **stacked pull requests** [`p019`]).
* **Retrieved Passages (Candidate):** `['p019', 'p017']` (`p025` missed by `top_k=2`).
* **Assistant Answer Summary:** Accurately describes stacked pull requests from `p019`, omits *"faster to review and easier to merge"*, and adds plausible-sounding claims about giant PRs causing *"unwieldy review, slower feedback loops, and harder-to-interpret checks"*.
* **Adjudicated Verdict:** `behavior=pass`, `correctness=fail`, `groundedness=fail` (`failure_attribution=both`).
* **Why:** Under `rubric_v1`, the LLM judge wrongly marked this `pass`. Under `rubric_v2`, omitting the explicit required fact fails `correctness`, and adding unsupported downsides not stated in `p019` or `p017` **fails `groundedness`**. This case is retained as a permanent repeatable check of the human review handoff.

---

## 4. Independent Two-Reviewer Protocol (Md Ashraf & Md Taher)

1. **Blinding:** Both reviewers grade the same stable blind IDs (`≥30` held-out outputs across both versions and all behavior types) with target version (`v1`/`v2`) and LLM judge verdicts hidden. Full retrieved passage text is accessible during review.
2. **Independent Storage:** Each reviewer's raw labels are stored separately (keyed by `blind_id + reviewer`) — never overwriting the other reviewer's labels.
3. **Raw Agreement Before Adjudication:** Compute and report raw human-human agreement and every disagreement **before** any discussion or adjudication.
4. **Adjudication:** Inspect the exact retrieved passages side-by-side against `rubric_v2` to record an explicit adjudicated decision (with reason and UTC timestamp), preserving both raw human labels and the original judge verdict.
5. **Advisory Gate Rule:** Keep deterministic checks and human review in charge whenever judge κ < `0.60`, critical failure recall is insufficient, or any run is incomplete.
