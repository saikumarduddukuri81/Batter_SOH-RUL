#!/usr/bin/env python3
"""Evaluate Tier-1 IsolationForest with a 3-cycle persistence threshold.

Single-cycle anomaly flags are treated as sensor noise; a cell is marked
defective only if it fails 3 consecutive early-life cycles (EFC < 20).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)

ANOMALY_FEATURES = [
    "R_internal",
    "dT_dt",
    "CC_CV_Ratio",
    "Variance",
    "Q_retention",
]
EFC_THRESHOLD = 20.0
PERSISTENCE_WINDOW = 3
TOTAL_CELLS_EXPECTED = 180


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_early_life_features(features_dir: Path) -> pd.DataFrame:
    parquet_files = sorted(features_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {features_dir}")

    frames: list[pd.DataFrame] = []
    for path in parquet_files:
        df = pd.read_parquet(path)
        df = df.copy()
        df["cell_id"] = path.stem
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    early = data.loc[data["EFC_k"] < EFC_THRESHOLD].copy()

    sort_cols = ["cell_id"]
    if "cycle_number" in early.columns:
        sort_cols.append("cycle_number")
    sort_cols.append("EFC_k")
    early = early.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    logger.info(
        "Loaded %d early-life rows (EFC < %.0f) from %d cells",
        len(early),
        EFC_THRESHOLD,
        early["cell_id"].nunique(),
    )
    return early


def load_tier1_pipeline(model_path: Path):
    artifact = joblib.load(model_path)
    if isinstance(artifact, dict) and "pipeline" in artifact:
        pipeline = artifact["pipeline"]
        features = artifact.get("features", ANOMALY_FEATURES)
    else:
        pipeline = artifact
        features = ANOMALY_FEATURES
    return pipeline, list(features)


def apply_persistence(df: pd.DataFrame, window: int = PERSISTENCE_WINDOW) -> pd.DataFrame:
    """Flag persistent defects: rolling sum of anomalies over `window` consecutive cycles >= window."""
    out = df.copy()
    rolling_sum = (
        out.groupby("cell_id", sort=False)["is_anomalous"]
        .rolling(window=window, min_periods=window)
        .sum()
        .reset_index(level=0, drop=True)
    )
    out["rolling_anomaly_sum"] = rolling_sum
    out["persistent_defect"] = rolling_sum >= float(window)
    return out


def evaluate_persistence(
    features_dir: Path,
    model_path: Path,
    metrics_json: Path,
    window: int = PERSISTENCE_WINDOW,
) -> dict:
    early = load_early_life_features(features_dir)
    pipeline, features = load_tier1_pipeline(model_path)

    missing = [c for c in features if c not in early.columns]
    if missing:
        raise KeyError(f"Missing anomaly features: {missing}")

    X = early[features].astype(float).fillna(0.0).to_numpy(dtype=float)
    predictions = pipeline.predict(X)
    early["is_anomalous"] = predictions == -1

    early = apply_persistence(early, window=window)

    original_anom_cells = sorted(
        early.loc[early["is_anomalous"], "cell_id"].unique().tolist()
    )
    persistent_cells = sorted(
        early.loc[early["persistent_defect"].fillna(False), "cell_id"]
        .unique()
        .tolist()
    )

    n_total_cells = int(early["cell_id"].nunique())
    denom = TOTAL_CELLS_EXPECTED if n_total_cells == TOTAL_CELLS_EXPECTED else n_total_cells
    defect_rate = 100.0 * len(persistent_cells) / max(denom, 1)

    logger.info("Original anomalous cells (any single-cycle flag): %d", len(original_anom_cells))
    logger.info(
        "Persistently defective cells (%d consecutive anomalous cycles): %d",
        window,
        len(persistent_cells),
    )
    logger.info(
        "Final defect rate: %.2f%% (%d persistent / %d total cells)",
        defect_rate,
        len(persistent_cells),
        denom,
    )
    if persistent_cells:
        logger.info("Persistent defect cell_ids: %s", ", ".join(persistent_cells))

    metrics = {
        "n_early_life_samples": int(len(early)),
        "n_early_life_cells": n_total_cells,
        "n_original_anomalous_cells": len(original_anom_cells),
        "n_persistent_defective_cells": len(persistent_cells),
        "defect_rate_percent": defect_rate,
        "persistence_window": window,
        "original_anomalous_cell_ids": original_anom_cells,
        "persistent_defective_cell_ids": persistent_cells,
        "model_path": str(model_path),
    }

    metrics_json.parent.mkdir(parents=True, exist_ok=True)
    with metrics_json.open("w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Wrote metrics → %s", metrics_json)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data" / "processed_data" / "features",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=ROOT / "models" / "tier1_anomaly.pkl",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=ROOT / "testing" / "tier1_persistence_metrics.json",
    )
    parser.add_argument("--window", type=int, default=PERSISTENCE_WINDOW)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)
    if not args.model_path.exists():
        raise SystemExit(
            f"Tier-1 model not found: {args.model_path}. "
            "Run: python training/tier1_anomaly.py"
        )
    evaluate_persistence(
        features_dir=args.features_dir,
        model_path=args.model_path,
        metrics_json=args.metrics_json,
        window=args.window,
    )


if __name__ == "__main__":
    main()
