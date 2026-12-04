# TrustLens (V1)

**Offline Regression Evaluation for a Document-Grounded FAQ Assistant**  
*One assistant, one adapter, two versions (`v1_baseline` vs. `v2_candidate`), and one traceable release decision.*

TrustLens evaluates whether a candidate update to a document-grounded GitHub Docs FAQ assistant degraded answer quality, separates **retrieval failures** from **generation failures**, checks a read-only **LLM-as-Judge** against **blinded human labels**, and exports an **Evaluation Evidence Report** with case-level reviewer overrides.

---

## Milestone 01 Submission Package
Start here for the Superbuilt AI progress review:
* **[Milestone 01 Full Submission](docs/milestone_01/MILESTONE_01_SUBMISSION.md)** — One-page scope & owners, draft rubric & labeling plan, 30-case live pilot results (`pilot_live_v1`), observed token/latency/cost summary, blinded human-vs-judge calibration (Cohen's κ & failure recall), and both walkthroughs (`pilot_003` caught regression + `pilot_015` judge disagreement).
* Individual standalone docs:
  * [01_one_page_scope.md](docs/milestone_01/01_one_page_scope.md)
  * [02_rubric_and_labeling_plan.md](docs/milestone_01/02_rubric_and_labeling_plan.md)
  * [03_pilot_evaluation_evidence_report.md](docs/milestone_01/03_pilot_evaluation_evidence_report.md)

---

## Quickstart (Clean Checkout)

```powershell
# 1. Install minimal dependencies
pip install -r requirements.txt

# 2. Run all unit & end-to-end offline tests (no API key needed)
python -m pytest -v

# 3. Verify deterministic replay on the saved 30-case live pilot (60/60 records, 0 mismatches)
python run_eval.py --replay runs/pilot_live_v1/records.jsonl

# 4. Run an offline dry-run of Baseline vs. Candidate
python run_eval.py --dry-run
```

### Live Run & Calibration Workflow (Requires `.env`)
```powershell
Copy-Item .env.example .env
# Add DEEPSEEK_API_KEY locally in .env (never commit .env)

# Run Baseline (v1_baseline) vs. Candidate (v2_candidate) on the 30-case pilot
python run_eval.py --run-id pilot_live_v1

# Do blinded human grading (hides v1/v2 and judge verdicts)
python grade_blind.py --run-dir runs/pilot_live_v1 --reviewer "Md Ashraf"

# Run read-only LLM-as-Judge (deepseek-reasoner, cached by model + rubric version)
python run_judge.py --run-dir runs/pilot_live_v1

# Compute Cohen's kappa, failure recall, overrides & regenerate Evidence Report
python run_calibrate.py --run-dir runs/pilot_live_v1
```

---

## Repository Structure

```text
TrustLens/
├── corpus/
│   ├── raw/                        # 10 frozen GitHub Docs Markdown articles (CC-BY-4.0)
│   ├── corpus_manifest.json        # Exact source URLs, SHA-256 hashes, CC-BY-4.0 attribution, split policy
│   └── passages.json               # 88 frozen passages (Pilot: p001-p032; Held-Out: p033-p088)
├── data/
│   └── pilot_v1.jsonl              # 30-case development pilot (15 answer, 8 clarify, 7 abstain)
├── docs/milestone_01/
│   └── MILESTONE_01_SUBMISSION.md  # Complete Milestone 01 progress submission
├── runs/pilot_live_v1/             # Saved live Baseline vs. Candidate run, judge results, blind labels & calibration
├── scripts/
│   └── build_corpus.py             # Deterministic corpus chunker & manifest builder
├── src/trustlens/
│   ├── retriever.py                # Deterministic pure-Python Okapi BM25 retriever
│   ├── configs.py                  # v1_baseline (top_k=5, strict) vs. v2_candidate (top_k=2, compact)
│   ├── assistant.py                # Single OpenAI-compatible target adapter (DeepSeek / dry-run)
│   ├── checks.py                   # Deterministic code checks (citations, RETRIEVAL_MISS, completion)
│   ├── pricing.py                  # Versioned token pricing table (conservative cost estimates)
│   ├── runner.py                   # Paired headless CLI runner, manifest export, deterministic replay
│   ├── judge.py                    # Read-only, tool-free LLM-as-Judge with versioned cache
│   ├── blind_grader.py             # Version-blinded stratified interactive human grader + CSV backup
│   └── calibrate.py                # Cohen's kappa, confusion counts, failure recall & Evidence Report builder
└── tests/
    ├── test_pipeline.py
    └── test_step5.py
```

---

## Corpus Attribution & License
Documentation passages in `corpus/` are adapted from **GitHub Docs** (`https://docs.github.com`), licensed under **Creative Commons Attribution 4.0 International (CC-BY-4.0)** (`https://github.com/github/docs/blob/main/LICENSE`), chunked deterministically into numbered passages for offline evaluation. See [corpus/corpus_manifest.json](corpus/corpus_manifest.json) for full per-article provenance and SHA-256 hashes.
