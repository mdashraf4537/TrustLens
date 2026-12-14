"""Root entry point for running the TrustLens LLM-as-Judge.

Examples:
  python run_judge.py --run-dir runs/pilot_live_v1 --dry-run
  python run_judge.py --run-dir runs/pilot_live_v1 --resume
  python run_judge.py --run-dir runs/pilot_live_v1
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trustlens.judge import main

if __name__ == "__main__":
    raise SystemExit(main())
