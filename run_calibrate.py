"""Root entry point for TrustLens judge calibration & Evaluation Evidence Report.

Example:
  python run_calibrate.py --run-dir runs/pilot_live_v1
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trustlens.calibrate import main

if __name__ == "__main__":
    raise SystemExit(main())
