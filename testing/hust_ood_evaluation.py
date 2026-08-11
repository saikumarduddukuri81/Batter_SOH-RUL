#!/usr/bin/env python3
"""Out-of-distribution evaluation: frozen MATR stacker → HUST feature matrix.

Strictly inference-only. Uses BatteryHealthStacker.load() so StandardScaler /
PLSR / Ridge / XGBoost all apply transform/predict (never fit) on HUST rows.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.stacker import PLSR_FEATURES, XGB_FEATURES, BatteryHealthStacker

logger = logging.getLogger(__name__)

FEATURE_COLS = PLSR_FEATURES + XGB_FEATURES


def configure_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def load_hust_features(features_dir: Path) -> pd.DataFrame:
    parquet_files = sorted(features_dir.glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files in {features_dir}")

    frames: list[pd.DataFrame] = []
    for path in parquet_files:
        df = pd.read_parquet(path)
        df = df.copy()
        df["cell_id"] = path.stem  # force filename-derived id (leakage-safe)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    logger.info(
        "Loaded %d HUST rows from %d cells",
        len(data),
        data["cell_id"].nunique(),
    )
    return data


def prepare_ood_frame(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURE_COLS + ["SOH", "RUL", "cell_id"] if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    out = df.copy()
    nan_before = int(out[FEATURE_COLS].isna().sum().sum())
    out[FEATURE_COLS] = out[FEATURE_COLS].fillna(0.0)
    out = out.loc[out[["SOH", "RUL"]].notna().all(axis=1)].reset_index(drop=True)
    logger.info(
        "OOD prep: imputed %d feature NaNs with 0; %d rows retained",
        nan_before,
        len(out),
    )
    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def run_ood_inference(
    df: pd.DataFrame,
    model_dir: Path,
) -> tuple[dict[str, dict[str, float]], pd.DataFrame]:
    """Frozen MATR stacker inference: SOH → chained RUL (no training)."""
    logger.info("Loading frozen MATR models from %s", model_dir)
    model = BatteryHealthStacker.load(model_dir)
    if not model.is_fitted_:
        raise RuntimeError("Loaded stacker is not marked fitted.")

    X = df[FEATURE_COLS]
    logger.info(
        "Running OOD inference on %d rows (transform-only; no fit)",
        len(X),
    )
    preds = model.predict(X)

    metrics = {
        "SOH": regression_metrics(df["SOH"].to_numpy(dtype=float), preds["Predicted_SOH"]),
        "RUL": regression_metrics(df["RUL"].to_numpy(dtype=float), preds["Predicted_RUL"]),
        "n_rows": int(len(df)),
        "n_cells": int(df["cell_id"].nunique()),
        "model_dir": str(model_dir),
    }

    result = df[["cell_id"]].copy()
    if "cycle_number" in df.columns:
        result["cycle_number"] = df["cycle_number"]
    result["SOH"] = df["SOH"]
    result["RUL"] = df["RUL"]
    result["Predicted_SOH"] = preds["Predicted_SOH"]
    result["Predicted_RUL"] = preds["Predicted_RUL"]
    return metrics, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data" / "processed_data" / "hust_features",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "models",
    )
    parser.add_argument(
        "--metrics-json",
        type=Path,
        default=ROOT / "testing" / "hust_ood_metrics.json",
    )
    parser.add_argument(
        "--predictions-csv",
        type=Path,
        default=ROOT / "testing" / "hust_ood_predictions.csv",
    )
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    configure_logging(args.verbose)

    if not (args.model_dir / "stacker_sklearn.joblib").exists():
        raise SystemExit(
            f"Frozen MATR models not found in {args.model_dir}. "
            "Train first with: python training/train_pipeline.py --model-dir models"
        )
    if not args.features_dir.exists():
        raise SystemExit(
            f"HUST features not found: {args.features_dir}. "
            "Run: python testing/hust_feature_extraction.py"
        )

    df = prepare_ood_frame(load_hust_features(args.features_dir))
    metrics, preds = run_ood_inference(df, args.model_dir)

    logger.info(
        "HUST OOD SOH → RMSE=%.5f  MAE=%.5f  R2=%.4f",
        metrics["SOH"]["RMSE"],
        metrics["SOH"]["MAE"],
        metrics["SOH"]["R2"],
    )
    logger.info(
        "HUST OOD RUL → RMSE=%.2f  MAE=%.2f  R2=%.4f",
        metrics["RUL"]["RMSE"],
        metrics["RUL"]["MAE"],
        metrics["RUL"]["R2"],
    )

    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    with args.metrics_json.open("w") as f:
        json.dump(metrics, f, indent=2)
    logger.info("Wrote metrics → %s", args.metrics_json)

    if args.predictions_csv:
        preds.to_csv(args.predictions_csv, index=False)
        logger.info("Wrote predictions → %s", args.predictions_csv)


if __name__ == "__main__":
    main()
