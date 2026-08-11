#!/usr/bin/env python3
"""Evaluate a saved BatteryHealthStacker on feature parquet files."""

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
from training.train import load_feature_matrix, prepare_dataframe

logger = logging.getLogger(__name__)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=ROOT / "data" / "processed_data" / "features",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=ROOT / "models",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=ROOT / "testing" / "predictions.csv",
        help="Optional path to write per-row predictions",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    df = prepare_dataframe(load_feature_matrix(args.features_dir))
    model = BatteryHealthStacker.load(args.model_dir)
    preds = model.predict(df[PLSR_FEATURES + XGB_FEATURES])

    soh_m = metrics(df["SOH"].to_numpy(), preds["Predicted_SOH"])
    rul_m = metrics(df["RUL"].to_numpy(), preds["Predicted_RUL"])
    logger.info("SOH  RMSE=%.5f MAE=%.5f R2=%.4f", soh_m["RMSE"], soh_m["MAE"], soh_m["R2"])
    logger.info("RUL  RMSE=%.2f MAE=%.2f R2=%.4f", rul_m["RMSE"], rul_m["MAE"], rul_m["R2"])

    report = {"SOH": soh_m, "RUL": rul_m, "n_rows": int(len(df))}
    report_path = args.model_dir / "test_metrics.json"
    with report_path.open("w") as f:
        json.dump(report, f, indent=2)
    logger.info("Wrote %s", report_path)

    if args.output_csv:
        out = df[["cell_id", "SOH", "RUL"]].copy()
        if "cycle_number" in df.columns:
            out.insert(1, "cycle_number", df["cycle_number"])
        out["Predicted_SOH"] = preds["Predicted_SOH"]
        out["Predicted_RUL"] = preds["Predicted_RUL"]
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.output_csv, index=False)
        logger.info("Wrote predictions to %s", args.output_csv)


if __name__ == "__main__":
    main()
