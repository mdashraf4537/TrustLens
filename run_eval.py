"""Root entry point for running TrustLens evaluations from the repo root.

Examples:
  python run_eval.py --validate-only
  python run_eval.py --dry-run
  python run_eval.py --split pilot
  python run_eval.py --run-id my_run --max-requests 10 --resume
  python run_eval.py --replay runs/<run_id>/records.jsonl
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trustlens.runner import main

if __name__ == "__main__":
    raise SystemExit(main())
