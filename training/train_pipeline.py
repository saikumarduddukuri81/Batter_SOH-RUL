#!/usr/bin/env python3
"""Optimized training pipeline entrypoint (RUL-cap + tuned PLSR/XGBoost).

Alias for ``training.train`` with production optimizations applied in
``training/stacker.py`` and ``training/train.py``:
  - Piecewise RUL target capping at 500 cycles
  - XGBoost: n_estimators=1000, lr=0.03, max_depth=4, L1/L2 regularization
  - early_stopping_rounds=30
  - PLSRegression(n_components=3)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.train import main

if __name__ == "__main__":
    main()
