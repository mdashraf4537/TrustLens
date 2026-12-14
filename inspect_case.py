"""Root entry point for TrustLens compact case inspection, explicit decisions, and local HTML review view.

Examples:
  # View prioritized review queue (incomplete, disputed, and regressions first)
  python inspect_case.py --run-dir runs/pilot_live_v1 --queue

  # Inspect one disputed case with full supporting & retrieved passages
  python inspect_case.py --run-dir runs/pilot_live_v1 --case-id pilot_015

  # Record an explicit timestamped human decision (preserving original verdict & history)
  python inspect_case.py --run-dir runs/pilot_live_v1 --case-id pilot_015 --decide override_fail --owner retrieval --reviewer "Md Taher" --reason "p025 missing; candidate added unsupported claims"

  # Export compact self-contained local HTML review page
  python inspect_case.py --run-dir runs/pilot_live_v1 --export-html
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trustlens.reviewer import main

if __name__ == "__main__":
    raise SystemExit(main())
