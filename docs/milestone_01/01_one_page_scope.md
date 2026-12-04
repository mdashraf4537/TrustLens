# TrustLens V1 — One-Page Scope & Ownership (Milestone 01)

## 1. Objective & Single V1 User Persona
* **Core Question:** When a team updates an internal FAQ assistant (prompt, retrieval depth, or model), did answers get worse—and can a reviewer trace the exact regression to **retrieval**, **generation**, or **the evaluator**?
* **V1 User:** One engineer deciding whether a candidate change to an English-language, document-grounded GitHub Docs FAQ assistant is safe to merge.
* **V1 Workflow:** One assistant, one Python adapter, two versions (`v1_baseline` vs. `v2_candidate`) evaluated on the same frozen corpus and paired test cases via a headless CLI runner, deterministic code checks, a calibrated read-only LLM-as-Judge, human blind review/overrides, and an **Evaluation Evidence Report**.

## 2. Frozen Corpus & License
* **Source:** 10 English articles downloaded via the official GitHub Docs Article Body API (`https://docs.github.com`, version `corpus_v1`, manifest at `corpus/corpus_manifest.json`).
* **License:** Creative Commons Attribution 4.0 International (**CC-BY-4.0**, `https://github.com/github/docs/blob/main/LICENSE`). Full attribution, source URLs, and SHA-256 hashes are recorded in `corpus/corpus_manifest.json`.
* **Zero-Leakage Topic Split (88 passages in `corpus/passages.json`):**
  * **Bucket A — Pilot (32 passages, `p001`–`p032`):** `github_basics`, `forks`, `branches`, `pull_requests` (used for the 30-case development pilot `data/pilot_v1.jsonl`).
  * **Bucket B — Held-Out (56 passages, `p033`–`p088`):** `issues`, `projects` (locked untouched for the upcoming 80-case frozen benchmark).
* **Data Handling:** Public docs + synthetic cases only. No customer logs, credentials, or PII leave the local workspace or enter provider logs.

## 3. Explicit V1 Exclusions (Deferred)
* Live production SDK/HTTP proxy, customer traffic logging, multi-tenancy, Slack/email alert integrations, embedding drift detection, automated red-team/jailbreak attack generation, legal compliance/certification claims (NIST/EU AI Act), public cloud hosting, and heavy React/FastAPI UI before headless CLI verification.

## 4. Owners & Reviewer Availability
* **Implementer / Primary Labeler:** Md Ashraf (AI Engineer / Core Fellow)
* **Independent Second Reviewer / Labeler:** `[TBD — confirm peer name & ≥2h availability for blinded 30-output held-out overlap before Milestone 02]`

## 5. Run Budget, Retries & Observed Pilot Cost (Estimates)
* **Target Model:** DeepSeek API (`deepseek-chat` → observed `deepseek-flash`), capped at `--max-requests 65`, `--max-retries 2`, 45s timeout.
* **Judge Model:** DeepSeek reasoning model (`deepseek-reasoner`), read-only/tool-free, versioned cache (`judge_model + rubric_version`), capped at `--max-requests 65`, `--max-retries 2`.
* **Observed 30-Case Pilot Cost (`pilot_live_v1`, 60 target calls, pricing `2026-12-deepseek-v1`):**
  * `v1_baseline` (`top_k=5`): 37,141 in / 4,384 out tokens, p50 953 ms, est. **\$0.0159 USD**
  * `v2_candidate` (`top_k=2`): 14,697 in / 8,377 out tokens, p50 1,556 ms, est. **\$0.0143 USD**
  * **Projected 80-Case Benchmark Run (160 target + 160 judge calls):** < **\$0.50 USD** total (conservative estimate). Any timeout, error, or budget-cap skip visibly marks the run `incomplete: true`.

## 6. Delivery Checkpoints
1. **Milestone 01 (Current):** One-page scope, frozen `corpus_v1`, 30-case `pilot_v1`, live Baseline vs. Candidate run, draft rubric, LLM judge + blinded human calibration, 2 walkthrough cases.
2. **Milestone 02:** Reproducible headless run on the frozen 80-case held-out benchmark (`p033`–`p088`) with manifest, paired records, reason codes, and deterministic replay check.
3. **Milestone 03:** Blinded second-reviewer human agreement (≥30 held-out outputs), held-out judge calibration (`κ ≥ 0.60` provisional threshold + failure recall), stability check with fresh calls.
4. **Milestone 04:** 3 predefined non-security seeded regressions + unchanged control, baseline comparison vs. Promptfoo/scripted baseline.
5. **Milestone 05:** README, license manifest, cost/latency/failure summary, reviewer override walkthrough, and final demo.
