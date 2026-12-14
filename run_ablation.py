"""Root entry point for TrustLens single-variable ablation analysis.

Separates retrieval-depth regressions (v2a_depth_only) from prompt-softening
regressions (v2b_prompt_only) against v1_baseline.

Examples:
  python run_eval.py --dry-run --ablation --max-requests 130 --run-id pilot_ablation_dryrun
  python run_judge.py --run-dir runs/pilot_ablation_dryrun --dry-run --max-requests 130
  python run_ablation.py --run-dir runs/pilot_ablation_dryrun
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trustlens.ablation import main

if __name__ == "__main__":
    raise SystemExit(main())
