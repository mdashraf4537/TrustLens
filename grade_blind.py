"""Root entry point for TrustLens blinded human grading.

Examples:
  python grade_blind.py --run-dir runs/pilot_live_v1 --reviewer "Md Ashraf"
  python grade_blind.py --run-dir runs/pilot_live_v1 --export-only
  python grade_blind.py --run-dir runs/pilot_live_v1 --import-csv runs/pilot_live_v1/blind_grading_sheet.csv --reviewer "Md Ashraf"
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trustlens.blind_grader import main

if __name__ == "__main__":
    raise SystemExit(main())
